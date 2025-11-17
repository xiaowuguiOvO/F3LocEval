import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as F
from torchvision.transforms import Normalize
import pytorch_lightning as pl
from torchvision import transforms
from torch.optim import AdamW
from warmup_scheduler import GradualWarmupScheduler

from model.unloc import Unloc
from diffusion_policy.diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

# Normalization stats, assuming these are constant and can be moved here
# RAY_STATS = {"min": torch.tensor([0.0]), "max": torch.tensor([20.0])}

# def normalize_data(data, stats):
#     stats['min'] = stats['min'].to(data.device)
#     stats['max'] = stats['max'].to(data.device)
#     ndata = (data - stats['min']) / (stats['max'] - stats['min'])
#     return ndata * 2 - 1

# def unnormalize_data(ndata, stats):
#     stats['min'] = stats['min'].to(ndata.device)
#     stats['max'] = stats['max'].to(ndata.device)
#     ndata = (ndata + 1) / 2
#     return ndata * (stats['max'] - stats['min']) + stats['min']


class FlonaLightningModule(pl.LightningModule):
    def __init__(self, config, noise_scheduler, image_log_freq):
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config
        self.noise_scheduler = noise_scheduler
        self.image_log_freq = image_log_freq
        self.aux_loss_weight = config.get("aux_loss_weight", 1)
        
        noise_pred_net = ConditionalUnet1D(
            input_dim=1,
            global_cond_dim=self.config["encoding_size"],
            down_dims=self.config["down_dims"],
            cond_predict_scale=self.config["cond_predict_scale"],
        )
        self.model = Unloc()

    def forward(self, obs_img, mask=None):
        return self.model(obs_img, mask)

    def calculate_unloc_loss(self, d_hat, b_hat, gt_depth):
        """
        根据 UnLoc 论文 (Eq. 5) 计算损失。
        L_d = log(b) + |d - d_gt| / b
        """
        epsilon = 1e-6
        abs_error = torch.abs(d_hat - gt_depth) # |d_i - d_i(s)|
        term_1 = torch.log(b_hat + epsilon) # log(b_i)
        term_2 = abs_error / (b_hat + epsilon) #|d_i - d_i(s)| / b_i
        
        loss = torch.mean(term_1 + term_2) # 在批次和射线维度上取平均
        
        # abs_error 的均值，用于记录
        mean_abs_error = torch.mean(abs_error)
        mean_uncertainty = torch.mean(b_hat)
        
        return loss, mean_abs_error, mean_uncertainty
    
    def training_step(self, batch, batch_idx):
        (
            obs_image,
            floorplan_image,
            pose,
            wh_tensor,
            ray
        ) = batch

        batch_obs_image = self.batch_image_transform(obs_image)
        # gt_depth = ray.unsqueeze(2)        
        
        d_hat, b_hat, attn_w = self.model(obs_img=batch_obs_image)
        
        loss, abs_error, uncertainty = self.calculate_unloc_loss(d_hat, b_hat, ray)
        
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('train_abs_error_mean', abs_error, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        self.log('train_uncertainty_mean', uncertainty, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        if self.trainer.is_global_zero:
            # Log standard train_loss. Note: This will now be the loss from rank 0, not the average.
            # Log expensive action loss periodically
            if (self.global_step + 1) % self.image_log_freq == 0:
                with torch.no_grad():
                    model_output_dict = self.model_output(
                        model=self.model,
                        noise_scheduler=self.noise_scheduler,
                        batch_obs_images=batch_obs_image,
                        pred_horizon=40,
                        action_dim=1,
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

        batch_obs_image = self.batch_image_transform(obs_image)

        d_hat, b_hat, attn_w = self.model(obs_img=batch_obs_image)

        loss, abs_error, uncertainty = self.calculate_unloc_loss(d_hat, b_hat, ray)
        
        self.log('val_loss', loss, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('val_abs_error_mean', abs_error, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
        self.log('val_uncertainty_mean', uncertainty, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
        # ==================== Action Loss Metric Calculation ====================
        model_output_dict = self.model_output(
            model=self.model,
            noise_scheduler=self.noise_scheduler,
            batch_obs_images=batch_obs_image,
            pred_horizon=40,
            action_dim=1,
            num_samples=1,
        )
        pred_actions = model_output_dict['actions']
        # Calculate MSE loss on the unnormalized actions
        action_loss = F.mse_loss(pred_actions, ray)
        self.log('val_action_loss', action_loss, on_epoch=True, logger=True, sync_dist=True)
        # =======================================================================
        
        return loss

    @staticmethod
    def to_numpy(tensor: torch.Tensor):
        return tensor.detach().cpu().numpy()

    @staticmethod
    def from_numpy(array: "np.ndarray"):
        return torch.from_numpy(array).float()

    def model_output(self, model, noise_scheduler, batch_obs_images, pred_horizon, action_dim, num_samples):
        d_hat, b_hat, attn_w = model(obs_img=batch_obs_images)

        return {
            'd': d_hat,
            'b': b_hat,
            'att': attn_w,
            # 'obsfloorplan_cond': None,
        }
    
    @staticmethod
    def batch_image_transform(image_batch):
        new_H = 420
        new_W = 560
        resized_batch = F.interpolate(image_batch, size=(new_H, new_W), mode='bicubic', align_corners=False)
        normalizer = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        normalized_batch = normalizer(resized_batch)
        return normalized_batch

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

