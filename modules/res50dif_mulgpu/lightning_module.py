import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchvision import transforms
from torch.optim import AdamW
from warmup_scheduler import GradualWarmupScheduler

from model.flona import f3dif
from diffusion_policy.diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

# Normalization stats, assuming these are constant and can be moved here
RAY_STATS = {"min": torch.tensor([0.0]), "max": torch.tensor([20.0])}

def normalize_data(data, stats):
    stats['min'] = stats['min'].to(data.device)
    stats['max'] = stats['max'].to(data.device)
    ndata = (data - stats['min']) / (stats['max'] - stats['min'])
    return ndata * 2 - 1

def unnormalize_data(ndata, stats):
    stats['min'] = stats['min'].to(ndata.device)
    stats['max'] = stats['max'].to(ndata.device)
    ndata = (ndata + 1) / 2
    return ndata * (stats['max'] - stats['min']) + stats['min']


class FlonaLightningModule(pl.LightningModule):
    def __init__(self, config, noise_scheduler, image_log_freq):
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config
        self.noise_scheduler = noise_scheduler
        self.image_log_freq = image_log_freq

        noise_pred_net = ConditionalUnet1D(
            input_dim=1,
            global_cond_dim=self.config["encoding_size"],
            down_dims=self.config["down_dims"],
            cond_predict_scale=self.config["cond_predict_scale"],
        )
        self.model = f3dif(noise_pred_net=noise_pred_net)

        self.transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def forward(self, func_name, **kwargs):
        return self.model(func_name, **kwargs)

    def training_step(self, batch, batch_idx):
        (
            obs_image,
            floorplan_image,
            pose,
            wh_tensor,
            ray
        ) = batch

        batch_obs_image = self.transform(obs_image)
        ray = ray.unsqueeze(2)
        
        # Normalize ray
        normalize_ray = normalize_data(ray, RAY_STATS)

        B = obs_image.shape[0]
        
        # Get vision features
        obsfloorplan_cond = self.model("vision_encoder", obs_img=batch_obs_image)

        # Sample noise to add to actions
        noise = torch.randn(normalize_ray.shape[:-1], device=self.device)

        # Sample a diffusion iteration for each data point
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=self.device).long()
        
        normalize_ray_squeezed = normalize_ray.squeeze(-1)

        # Add noise to the clean images according to the noise magnitude at each diffusion iteration
        noisy_action = self.noise_scheduler.add_noise(normalize_ray_squeezed, noise, timesteps)
        
        # Predict the noise residual
        noise_pred = self.model("noise_pred_net", sample=noisy_action, timestep=timesteps, global_cond=obsfloorplan_cond)
        
        # L2 loss
        loss = F.mse_loss(noise_pred, noise)

        # --- Logging Block ---
        # In DDP, explicitly log only from the global_zero process to ensure metrics are sent correctly.
        if self.trainer.is_global_zero:
            # Log standard train_loss. Note: This will now be the loss from rank 0, not the average.
            self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

            # Log expensive action loss periodically
            if (self.global_step + 1) % self.image_log_freq == 0:
                with torch.no_grad():
                    model_output_dict = self.model_output(
                        model=self.model,
                        noise_scheduler=self.noise_scheduler,
                        batch_obs_images=batch_obs_image,
                        pred_horizon=ray.shape[1],
                        action_dim=ray.shape[2],
                        num_samples=1,
                    )
                    pred_actions = model_output_dict['actions']
                    action_loss = F.mse_loss(pred_actions, ray)
                    # Use log_metrics for sparse logging to avoid interpolation
                    self.logger.log_metrics({'train_action_loss': action_loss}, step=self.global_step)
        
        return loss

    def validation_step(self, batch, batch_idx):
        (
            obs_image,
            floorplan_image,
            pose,
            wh_tensor,
            ray
        ) = batch

        batch_obs_image = self.transform(obs_image)
        gt_ray = ray.unsqueeze(2)
        
        # Normalize ray for diffusion loss calculation
        normalize_ray = normalize_data(gt_ray, RAY_STATS)
        B = obs_image.shape[0]

        # Get vision features
        obsfloorplan_cond = self.model("vision_encoder", obs_img=batch_obs_image)

        # Sample noise to add to actions
        noise = torch.randn(normalize_ray.shape[:-1], device=self.device)

        # Sample a diffusion iteration for each data point
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=self.device).long()
        
        normalize_ray_squeezed = normalize_ray.squeeze(-1)
        
        # Add noise to the clean images according to the noise magnitude at each diffusion iteration
        noisy_actions = self.noise_scheduler.add_noise(normalize_ray_squeezed, noise, timesteps)
        
        # Predict the noise residual
        noise_pred = self.model("noise_pred_net", sample=noisy_actions, timestep=timesteps, global_cond=obsfloorplan_cond)

        # L2 loss for diffusion
        val_loss = F.mse_loss(noise_pred, noise)
        self.log('val_loss', val_loss, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        # ==================== Action Loss Metric Calculation ====================
        # Get predicted actions by running the full sampling process
        model_output_dict = self.model_output(
            model=self.model,
            noise_scheduler=self.noise_scheduler,
            batch_obs_images=batch_obs_image,
            pred_horizon=gt_ray.shape[1], # 40
            action_dim=gt_ray.shape[2], # 1
            num_samples=1,
        )
        pred_actions = model_output_dict['actions']

        # Calculate MSE loss on the unnormalized actions
        action_loss = F.mse_loss(pred_actions, gt_ray)
        self.log('val_action_loss', action_loss, on_epoch=True, logger=True, sync_dist=True)
        # =======================================================================
        
        return val_loss

    @staticmethod
    def to_numpy(tensor: torch.Tensor):
        return tensor.detach().cpu().numpy()

    @staticmethod
    def from_numpy(array: "np.ndarray"):
        return torch.from_numpy(array).float()

    def model_output(self, model, noise_scheduler, batch_obs_images, pred_horizon, action_dim, num_samples):
        obsfloorplan_cond = model("vision_encoder", obs_img=batch_obs_images)
        obsfloorplan_cond_fused = obsfloorplan_cond.repeat_interleave(num_samples, dim=0)

        # initialize action from Gaussian noise
        noisy_diffusion_output = torch.randn(
            (len(obsfloorplan_cond_fused), pred_horizon), device=self.device)
        diffusion_output = noisy_diffusion_output

        for k in noise_scheduler.timesteps:
            # predict noise
            noise_pred = model(
                "noise_pred_net",
                sample=diffusion_output,
                timestep=k.unsqueeze(-1).repeat(diffusion_output.shape[0]).to(self.device),
                global_cond=obsfloorplan_cond_fused
            )

            # inverse diffusion step (remove noise)
            diffusion_output = noise_scheduler.step(
                model_output=noise_pred,
                timestep=k,
                sample=diffusion_output
            ).prev_sample

        normalized_actions = diffusion_output
        normalized_actions = normalized_actions.unsqueeze(-1)
        
        # unnormalize
        actions = unnormalize_data(normalized_actions, RAY_STATS)

        return {
            'actions': actions,
            'obsfloorplan_cond': obsfloorplan_cond,
        }

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=float(self.config["lr"]))
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config["epochs"]
        )
        
        if self.config.get("warmup", False):
            scheduler = GradualWarmupScheduler(
                optimizer,
                multiplier=1,
                total_epoch=self.config["warmup_epochs"],
                after_scheduler=scheduler,
            )
            
        return [optimizer], [scheduler]

    def on_train_epoch_end(self):
        # Log the learning rate at the end of each training epoch
        if self.trainer.is_global_zero: # 确保只从主进程记录，避免重复
            current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
            self.log('lr', current_lr, on_epoch=True, logger=True)

