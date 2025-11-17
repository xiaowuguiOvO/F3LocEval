
import os
import itertools
from typing import  Optional
# from prettytable import PrettyTable

import tqdm
import numpy as np
import yaml
import wandb
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torchvision import transforms
import torchvision.transforms.functional as TF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy
import matplotlib.gridspec as gridspec

from training.Logger import Logger
from model.data_utils import VISUALIZATION_IMAGE_SIZE
from model.data_utils import to_global_coords, img_path_to_data_and_point_transfer
from torchvision.transforms import Normalize

ACTION_STATS = {}
ACTION_STATS["min"] = np.array([-2.5, -4])
ACTION_STATS["max"] = np.array([5, 4])
RAY_STATS = {"min": np.array([0.0]), "max": np.array([20.0])}
RED = np.array([1, 0, 0])
GREEN = np.array([0, 1, 0])
CYAN = np.array([0, 1, 1])
MAGENTA = np.array([1, 0, 1])

def batch_image_transform(image_batch, input_size=518):
    new_H = 420
    new_W = 560
    resized_batch = F.interpolate(image_batch, size=(new_H, new_W), mode='bicubic', align_corners=False)
    normalizer = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    normalized_batch = normalizer(resized_batch)
    return normalized_batch

def _compute_losses_flona(
    ema_model,
    noise_scheduler,
    batch_obs_image,
    batch_floorplan_image,
    batch_pose_label: torch.Tensor,
    device: torch.device,
    d_min,
    d_max,
    d_hyp,
    D,
):
    """
    Compute losses for distance and action prediction.
    """
    pred_horizon = 40
    action_dim = batch_pose_label.shape[2]
    num_samples = 1
    model_output_dict = model_output(
        ema_model,
        noise_scheduler,
        batch_obs_image,
        batch_floorplan_image,
        pred_horizon,
        action_dim,
        num_samples,
        device=device,
    )
    actions = model_output_dict['actions']
    obsfloorplan_cond = model_output_dict['obsfloorplan_cond']

    d_vals = torch.linspace(d_min ** d_hyp, d_max ** d_hyp, D, device=obsfloorplan_cond.device) ** (1 / d_hyp)  # (D,)
    # for probability volume using soft-max
    prob = F.softmax(obsfloorplan_cond, dim=-1)  # (N, fW, D)
    # weighted average
    d = torch.sum(prob * d_vals, dim=-1)  # (N, fW)

    loss_aux = F.l1_loss(d, batch_pose_label.squeeze(2))
    loss_aux += 1 - F.cosine_similarity(d, batch_pose_label.squeeze(2)).mean()

    def action_reduce(unreduced_loss: torch.Tensor):
        # Reduce over non-batch dimensions to get loss per batch element
        while unreduced_loss.dim() > 1:
            unreduced_loss = unreduced_loss.mean(dim=-1)
        return unreduced_loss.mean()


    action_loss = action_reduce(F.mse_loss(actions, batch_pose_label, reduction="none"))

    results = {
        "action_loss": action_loss,
        "aux_loss": loss_aux,
    }
    return results

def train_flona(
    model: nn.Module,
    ema_model: EMAModel,
    optimizer: AdamW,
    dataloader: DataLoader,
    transform: transforms,
    device: torch.device,
    noise_scheduler: DDPMScheduler,
    project_folder: str,
    epoch: int,
    alpha: float = 1e-4,
    print_log_freq: int = 100,
    wandb_log_freq: int = 10,
    image_log_freq: int = 1000,
    num_images_log: int = 8,
    use_wandb: bool = True,
    d_min: float = 0.1,
    d_max: float = 15.0,
    d_hyp: float = -0.2,
    D: int = 128,
):
    """
    Train the model for one epoch.

    Args:
        model: model to train
        ema_model: exponential moving average model
        optimizer: optimizer to use
        dataloader: dataloader for training
        transform: transform to use
        device: device to use
        noise_scheduler: noise scheduler to train with 
        project_folder: folder to save images to
        epoch: current epoch
        alpha: weight of action loss
        print_log_freq: how often to print loss
        wand_log_freq: how often to log to wandb
        image_log_freq: how often to log images
        num_images_log: number of images to log
        use_wandb: whether to use wandb
    """
    model.train()
    num_batches = len(dataloader)
    action_loss_logger = Logger("action_loss", "train", window_size=print_log_freq)
    aux_loss_logger = Logger("aux_loss", "train", window_size=print_log_freq)

    loggers = {
        "action_loss": action_loss_logger,
        "aux_loss": aux_loss_logger,
    }
   
    with tqdm.tqdm(dataloader, desc="Train Batch", leave=False) as tepoch:
        for i, data in enumerate(tepoch):
            (
                obs_image,
                floorplan_image,
                pose,
                wh_tensor,
                ray
            ) = data

            # obs_images = torch.split(obs_image, 3, dim=1)
            batch_viz_floorplan_image = floorplan_image
            batch_viz_obs_image = TF.resize(obs_image, (480, 640))
            obs_image = obs_image.to(device) 
            batch_obs_image = batch_image_transform(obs_image, input_size=518)
            batch_floorplan_image = transform(floorplan_image).to(device)
            # pose = pose.unsqueeze(1).to(device)
            
            # normalize
            ray = ray.unsqueeze(2).to(device)
            ray_np = to_numpy(ray)
            normalize_ray_np = normalize_data(ray_np, RAY_STATS)
            normalize_ray = from_numpy(normalize_ray_np).to(device)
            
            B = obs_image.shape[0]
            obsfloorplan_cond = model("vision_encoder", obs_img=batch_obs_image)

            d_vals = torch.linspace(d_min ** d_hyp, d_max ** d_hyp, D, device=obsfloorplan_cond.device) ** (1 / d_hyp)  # (D,)
            # for probability volume using soft-max
            prob = F.softmax(obsfloorplan_cond, dim=-1)  # (N, fW, D)
            # weighted average
            d = torch.sum(prob * d_vals, dim=-1)  # (N, fW)

            loss_aux = F.l1_loss(d, ray.squeeze(2))
            loss_aux += 1 - F.cosine_similarity(d, ray.squeeze(2)).mean()

            # Sample noise to add to actions
            noise = torch.randn(normalize_ray.shape[:-1], device=device)

            # Sample a diffusion iteration for each data point
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,(B,), device=device).long()
            normalize_ray_squeezed = normalize_ray.squeeze(-1) # <--- 添加或确保这行存在并被使用！

            # Add noise to the clean images according to the noise magnitude at each diffusion iteration
            noisy_action = noise_scheduler.add_noise(normalize_ray_squeezed, noise, timesteps)
            # Predict the noise residual
            noise_pred = model("noise_pred_net", sample=noisy_action, timestep=timesteps, global_cond=obsfloorplan_cond)
            
            def action_reduce(unreduced_loss: torch.Tensor):
                # Reduce over non-batch dimensions to get loss per batch element
                while unreduced_loss.dim() > 1:
                    unreduced_loss = unreduced_loss.mean(dim=-1)              
                return unreduced_loss.mean()
            # L2 loss
            diffusion_loss = action_reduce(F.mse_loss(noise_pred, noise, reduction="none"))
            
            # Total loss
            loss = diffusion_loss + alpha * loss_aux

            # Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update Exponential Moving Average of the model weights
            ema_model.step(model)

            # Logging
            loss_cpu = loss.item()
            tepoch.set_postfix(loss=loss_cpu)
            if use_wandb:
                wandb.log({"train_loss": loss_cpu})
                wandb.log({"aux_loss": loss_aux.item()})
                wandb.log({"diffusion_loss": diffusion_loss.item()})

            ema_model.averaged_model = copy.deepcopy(model)
            if i % print_log_freq == 0:
                losses = _compute_losses_flona(
                            ema_model.averaged_model,
                            noise_scheduler,
                            batch_obs_image,
                            batch_floorplan_image,
                            ray.to(device),
                            device,
                            d_min,
                            d_max,
                            d_hyp,
                            D,
                        )
                
                for key, value in losses.items():
                    if key in loggers:
                        logger = loggers[key]
                        logger.log_data(value.item())
            
                data_log = {}
                for key, logger in loggers.items():
                    data_log[logger.full_name()] = logger.latest()
                    if i % print_log_freq == 0 and print_log_freq != 0:
                        print(f"(epoch {epoch}) (batch {i}/{num_batches - 1}) {logger.display()}")

                if use_wandb and i % wandb_log_freq == 0 and wandb_log_freq != 0:
                    wandb.log(data_log, commit=True)
            
            if use_wandb and image_log_freq > 0 and i % image_log_freq == 0:
                num_to_log = min(num_images_log, B)
                for k in range(num_to_log):
                    visualize_floorplan_rays(
                        ema_model.averaged_model,
                        noise_scheduler,
                        obs_image[k],
                        floorplan_image[k],
                        batch_viz_floorplan_image[k],
                        pose[k],
                        ray[k],
                        wh_tensor[k],
                        device,
                        epoch,
                        k,
                        use_wandb
                    )

def visualize_floorplan_rays(
    ema_model,
    noise_scheduler,
    obs_image,
    floorplan_image,
    viz_floorplan_image,
    pose,
    gt_ray,
    wh_tensor,
    device,
    epoch,
    sample_idx,
    use_wandb=True
):
    """
    Generates a plot comparing predicted and GT rays on the floorplan and logs to wandb.
    """
    try:
        # Get data for the k-th sample
        gt_ray_k = gt_ray
        obs_image_k = obs_image.unsqueeze(0).to(device)
        floorplan_image_k = floorplan_image.unsqueeze(0).to(device)
        
        # Use the untransformed, original floorplan for visualization
        floorplan_np = viz_floorplan_image.cpu().numpy().transpose(1, 2, 0)
        # Ensure it's a writable copy
        floorplan_np = np.ascontiguousarray(floorplan_np)

        pose_k = pose.cpu().numpy()
        
        # --- Generate Prediction ---
        with torch.no_grad():
            model_output_dict = model_output(
                model=ema_model,
                noise_scheduler=noise_scheduler,
                batch_obs_images=obs_image_k,
                batch_floorplan_images=floorplan_image_k,
                pred_horizon=40,
                action_dim=1,
                num_samples=1,
                device=device,
            )
            pred_ray_tensor = model_output_dict['actions']

        gt_ray_np = gt_ray_k.squeeze().cpu().numpy()
        pred_ray_np = pred_ray_tensor.squeeze().cpu().numpy()

        # --- Coordinate Transformation and Drawing ---
        pixels_per_meter = 1 / 0.01

        # Get original image size from wh_tensor
        w0, h0 = wh_tensor[0].item(), wh_tensor[1].item()

        # Get resized image size (this is the size of the image we are plotting on)
        h_resized, w_resized = floorplan_np.shape[:2]

        # Agent's metric position and yaw
        agent_x_metric, agent_y_metric, yaw = pose_k[0], pose_k[1], pose_k[2]

        # Convert agent's metric position to pixel coordinates in the original image
        agent_pos_orig_pix = np.array([agent_x_metric, agent_y_metric]) * pixels_per_meter + np.array([w0 / 2, h0 / 2])

        # Scale original pixel coordinates to resized image pixel coordinates
        # Note: using w_resized for scaling both assuming aspect ratio is preserved.
        agent_pos_resized_pix = agent_pos_orig_pix * (w_resized / w0)
        agent_x_pix, agent_y_pix = agent_pos_resized_pix[0], agent_pos_resized_pix[1]

        # Ray angles based on non-uniform distribution from label generation
        ray_n = 40
        # The FOV for visualization is 108 degrees.
        fov_rad = np.deg2rad(108)
        
        # This logic mimics the provided label generation script.
        # It simulates projecting pixels to angles for a perspective camera.
        # focal length = (image_width / 2) / tan(fov / 2)
        focal_length_pix = (ray_n / 2) / np.tan(fov_rad / 2)
        
        # Create angles for 40 "pixels" spread across the image plane.
        pixel_coords_y = np.arange(ray_n) - (ray_n - 1) / 2
        
        # The original script flips the angles, to go from left to right.
        center_angs = np.flip(np.arctan2(pixel_coords_y, focal_length_pix))
        
        ray_angles = yaw + center_angs

        # Create plot
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(floorplan_np)

        # Draw rays
        for j in range(40):
            # Ground Truth Ray
            gt_dist_metric = gt_ray_np[j]
            gt_end_x_metric = agent_x_metric + gt_dist_metric * np.cos(ray_angles[j])
            gt_end_y_metric = agent_y_metric + gt_dist_metric * np.sin(ray_angles[j])
            gt_end_orig_pix = np.array([gt_end_x_metric, gt_end_y_metric]) * pixels_per_meter + np.array([w0 / 2, h0 / 2])
            gt_end_resized_pix = gt_end_orig_pix * (w_resized / w0)
            ax.plot([agent_x_pix, gt_end_resized_pix[0]], [agent_y_pix, gt_end_resized_pix[1]], 'g-', linewidth=0.5, alpha=0.8)

            # Predicted Ray
            pred_dist_metric = pred_ray_np[j]
            pred_end_x_metric = agent_x_metric + pred_dist_metric * np.cos(ray_angles[j])
            pred_end_y_metric = agent_y_metric + pred_dist_metric * np.sin(ray_angles[j])
            pred_end_orig_pix = np.array([pred_end_x_metric, pred_end_y_metric]) * pixels_per_meter + np.array([w0 / 2, h0 / 2])
            pred_end_resized_pix = pred_end_orig_pix * (w_resized / w0)
            ax.plot([agent_x_pix, pred_end_resized_pix[0]], [agent_y_pix, pred_end_resized_pix[1]], 'r-', linewidth=0.5, alpha=0.8)

        # Draw agent position
        ax.add_artist(plt.Circle((agent_x_pix, agent_y_pix), radius=2, color='blue'))
        
        ax.set_title(f'Sample {sample_idx} - Ray Viz (Epoch {epoch})')
        ax.set_xlim(0, w_resized)
        ax.set_ylim(h_resized, 0)
        
        if use_wandb:
            wandb.log({f"Evaluation/Floorplan_Ray_Viz_{sample_idx}": wandb.Image(fig)})
        plt.close(fig)
    except Exception as e:
        print(f"Could not generate ray visualization for sample {sample_idx}: {e}")

def evaluate_flona(
    ema_model: EMAModel,
    dataloader: DataLoader,
    transform: transforms,
    device: torch.device,
    noise_scheduler: DDPMScheduler,
    project_folder: str,
    epoch: int,
    print_log_freq: int = 100,
    wandb_log_freq: int = 10,
    image_log_freq: int = 1000,
    num_images_log: int = 8,
    eval_fraction: float = 0.25,
    use_wandb: bool = True,
    d_min: float = 0.1,
    d_max: float = 15.0,
    d_hyp: float = -0.2,
    D: int = 128,
):
    """
    Evaluate the model on the given evaluation dataset.

    Args:
        ema_model (nn.Module): exponential moving average version of model to evaluate
        dataloader (DataLoader): dataloader for eval
        transform (transforms): transform to apply to images
        device (torch.device): device to use for evaluation
        noise_scheduler: noise scheduler to evaluate with 
        project_folder (string): path to project folder
        epoch (int): current epoch
        print_log_freq (int): how often to print logs 
        wandb_log_freq (int): how often to log to wandb
        image_log_freq (int): how often to log images
        num_images_log (int): number of images to log
        eval_fraction (float): fraction of data to use for evaluation
        use_wandb (bool): whether to use wandb for logging
    """
    ema_model = ema_model.averaged_model
    ema_model.eval()
    
    num_batches = len(dataloader)

    action_loss_logger = Logger("action_loss", "test", window_size=print_log_freq)
    aux_loss_logger = Logger("aux_loss", "train", window_size=print_log_freq)

    loggers = {
        "action_loss": action_loss_logger,
        "aux_loss": aux_loss_logger,
    }

    num_batches = max(int(num_batches * eval_fraction), 1)

    total_diffusion_loss = 0.0
    total_aux_loss = 0.0
    total_action_loss = 0.0

    with torch.no_grad():   
        with tqdm.tqdm(
            itertools.islice(dataloader, num_batches),    # only evaluate on a subset of the data
            total=num_batches, 
            dynamic_ncols=True, 
            desc=f"Evaluating for epoch {epoch}", 
            leave=False) as tepoch:
            for i, data in enumerate(tepoch):
                (
                    obs_image, 
                    floorplan_image,
                    pose,    # (b, 3)    metric coordinate
                    wh_tensor,
                    ray
                ) = data
                
                # obs_images = torch.split(obs_image, 3, dim=1)   # tuple, containing L*(b,3,h,w) tensors
                batch_viz_floorplan_image = floorplan_image
                batch_viz_obs_image = TF.resize(obs_image, (480, 640))
                obs_image = obs_image.to(device) 
                batch_obs_image = batch_image_transform(obs_image, input_size=518)
                batch_floorplan_image = transform(floorplan_image).to(device)
                # pose = pose.unsqueeze(1).to(device)
                ray = ray.unsqueeze(2).to(device)
                ray_np = to_numpy(ray)
                normalize_ray_np = normalize_data(ray_np, RAY_STATS)
                normalize_ray = from_numpy(normalize_ray_np).to(device)
                
                
                B = ray.shape[0]
                obsfloorplan_cond = ema_model("vision_encoder", obs_img=batch_obs_image)
                # obsfloorplan_cond = obsfloorplan_cond.flatten(start_dim=1)

                # Sample noise to add to actions
                noise = torch.randn(normalize_ray.shape[:-1], device=device) # [B, 40]

                # Sample a diffusion iteration for each data point
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (B,), device=device
                ).long()
                
                normalize_ray_squeezed = normalize_ray.squeeze(-1) # [B, 40]
                noisy_actions = noise_scheduler.add_noise(normalize_ray_squeezed, noise, timesteps) # [B, 40]
                noise_pred = ema_model("noise_pred_net", sample=noisy_actions, timestep=timesteps, global_cond=obsfloorplan_cond)
                
                
                # L2 loss
                loss = nn.functional.mse_loss(noise_pred, noise)
                
                # Logging
                loss_cpu = loss.item()
                total_diffusion_loss += loss_cpu
                tepoch.set_postfix(loss=loss_cpu)
                
                # ==================== Ray Visualization on Floorplan ====================
                if use_wandb and image_log_freq > 0 and i % image_log_freq == 0:
                    num_to_log = min(num_images_log, B)
                    for k in range(num_to_log):
                        visualize_floorplan_rays(
                            ema_model,
                            noise_scheduler,
                            obs_image[k],
                            floorplan_image[k],
                            batch_viz_floorplan_image[k],
                            pose[k],
                            ray[k],
                            wh_tensor[k],
                            device,
                            epoch,
                            k,
                            use_wandb
                        )
                # =======================================================================

                
                losses = _compute_losses_flona(
                        ema_model,
                        noise_scheduler,
                        batch_obs_image,
                        batch_floorplan_image,
                        ray.to(device),
                        device,
                        d_min,
                        d_max,
                        d_hyp,
                        D,
                    )
                
                total_aux_loss += losses['aux_loss'].item()
                total_action_loss += losses['action_loss'].item()
                
                
                # if i % print_log_freq == 0 and print_log_freq != 0:
                #     losses = _compute_losses_flona(
                #         ema_model,
                #         noise_scheduler,
                #         batch_obs_image,
                #         batch_floorplan_image,
                #         ray.to(device),
                #         device,
                #         d_min,
                #         d_max,
                #         d_hyp,
                #         D,
                #     )

                #     for key, value in losses.items():
                #         if key in loggers:
                #             logger = loggers[key]
                #             logger.log_data(value.item())

                #     data_log = {}
                #     for key, logger in loggers.items():
                #         data_log[logger.full_name()] = logger.latest()
                #         if i % print_log_freq == 0 and print_log_freq != 0:
                #             print(f"(epoch {epoch}) (batch {i}/{num_batches - 1}) {logger.display()}")

                #     if use_wandb and i % wandb_log_freq == 0 and wandb_log_freq != 0:
                #         wandb.log(data_log, commit=True)
    
    if num_batches > 0:
        avg_diffusion_loss = total_diffusion_loss / num_batches
        avg_aux_loss = total_aux_loss / num_batches
        avg_action_loss = total_action_loss / num_batches
        
        if use_wandb:
            wandb.log({"avg_diffusion_eval_loss": avg_diffusion_loss}) 
            wandb.log({"avg_aux_eval_loss": avg_aux_loss})
            wandb.log({"avg_action_eval_loss": avg_action_loss})
        else:
            print(f"Epoch {epoch} Average Diffusion Eval Loss: {avg_diffusion_loss}")
            print(f"Epoch {epoch} Average Aux Eval Loss: {avg_aux_loss}")
            print(f"Epoch {epoch} Average Action Eval Loss: {avg_action_loss}")
            
    
def execute_model(
    model: nn.Module,
    cur_pos: np.ndarray,        # np.array (1,2)   
    cur_heading: np.ndarray,    # np.array (1,2)
    # cur_pos_f3: np.ndarray, # np.array (1,3)      
    # cur_heading_f3: np.ndarray, # np.array (1,3)  
    goal_pos: np.ndarray,       # np.array (1,2)
    # img_paths: List[str],       # list of image paths
    # floorplan_path: str,        # floorplan path
    cur_obs: torch.Tensor,        # torch.tensor(L,3,h,w)
    floorplan: torch.Tensor,      # torch.tensor (1,3,h,w)
    metric_waipoint_spacing: float,
    waypoint_spacing: float,
    transform: transforms,
    device: torch.device,
    noise_scheduler: DDPMScheduler,
    floorplan_ary: np.ndarray,
    log_add: str = None,
):
    """
    Execute the model on the given data.
    Args:
        ema_model: exponential moving average model
        cur_pos: current position
        goal_pos: goal position
        # img_paths: list of image paths
        # floorplan_path: floorplan path
        cur_obs: current observation
        floorplan: floorplan
        transform: transform to apply to images
        device: device to use for evaluation
        noise_scheduler: noise scheduler to evaluate with 
        log_folder: folder to save images to
    """
    model.eval()
    
    cur_pos = torch.as_tensor(cur_pos, dtype=torch.float32)
    cur_heading = torch.as_tensor(cur_heading, dtype=torch.float32)
    goal_pos = torch.as_tensor(goal_pos, dtype=torch.float32)
    cur_obs = torch.as_tensor(cur_obs, dtype=torch.float32)
    floorplan = torch.as_tensor(floorplan, dtype=torch.float32)
    cur_pos /= metric_waipoint_spacing * waypoint_spacing
    cur_heading /= metric_waipoint_spacing * waypoint_spacing
    goal_pos /= metric_waipoint_spacing * waypoint_spacing
    cur_obss = torch.split(cur_obs, 1, dim=0)
    batch_cur_obss = [transform(obs) for obs in cur_obss]
    batch_cur_obss = torch.cat(batch_cur_obss, dim=1).to(device)  # (1,3*L,h,w)
    batch_floorplan = transform(floorplan).to(device)  # (1,3,h,w)
    

    
    model_output_dict = model_output(
        model,
        noise_scheduler,
        batch_cur_obss,
        batch_floorplan,
        32,
        2,
        30,
        goal_pos,
        cur_pos,
        cur_heading,
        device=device,
    )
    actions = model_output_dict['actions'].mean(dim=0)  # [1,8,2]
    

    distance = model_output_dict['distance']

    actions_normed_global = to_global_coords(to_numpy(actions), to_numpy(cur_pos).squeeze(0), to_numpy(cur_heading).squeeze(0))
    actions_meter_global = actions_normed_global * metric_waipoint_spacing * waypoint_spacing
    

    if log_add is not None:
        save_action = actions.cpu().detach().numpy()
        gs = gridspec.GridSpec(6, 6)
        gs.update(wspace = 0.9, hspace = 0.7)
        ax1 = plt.subplot(gs[:2, :2])
        ax2 = plt.subplot(gs[:2, 2:])
        ax3 = plt.subplot(gs[2:, :3])
        ax4 = plt.subplot(gs[2:, 3:])
        
        goal_pos_metric = goal_pos * metric_waipoint_spacing * waypoint_spacing
        floor_width = floorplan_ary.shape[0]
        end_xy = np.flip((np.array(goal_pos_metric[0]) / 0.01 + floor_width / 2.0)).astype(int)
        start_xy = np.flip((np.array(goal_pos_metric[0]) / 0.01 + floor_width / 2.0)).astype(int)
        floorplan_ary[max(0, end_xy[0]-5) : min(end_xy[0]+5, floorplan_ary.shape[0]), max(0, end_xy[1]-5) : min(end_xy[1]+5, floorplan_ary.shape[1]), :] = np.array([0, 0, 255, 255])
        
        ax1.imshow(cur_obs[-1].permute(1,2,0).cpu().detach().numpy())
        ax2.plot(save_action[:,0], save_action[:,1], marker = '.')
        for i, xy in enumerate(actions_meter_global):
            map_xy = np.flip((np.array(xy) / 0.01 + floor_width / 2.0)).astype(int)
            if i == 0:
                start_xy = map_xy
            if i < 8:
                color = np.array([255, 0, 0, 255])
                floorplan_ary[map_xy[0]-2 : map_xy[0]+2, map_xy[1]-2 : map_xy[1]+2, :] = color
            else:
                color = np.array([0, 255, 0, 30])
                floorplan_ary[map_xy[0]-1 : map_xy[0]+1, map_xy[1]-1 : map_xy[1]+1, :] = color
            
        ax3.imshow(floorplan_ary[max(0, start_xy[0]-200) : min(start_xy[0]+200, floorplan_ary.shape[0]), max(0, start_xy[1]-200) : min(start_xy[1]+200, floorplan_ary.shape[1]), :])
        ax4.imshow(floorplan_ary)

        plt.savefig(os.path.join(log_add))
    
    return actions_meter_global    
    
# normalize data
def get_data_stats(data):
    data = data.reshape(-1,data.shape[-1])
    stats = {
        'min': np.min(data, axis=0),
        'max': np.max(data, axis=0)
    }
    return stats

def normalize_data(data, stats):
    # nomalize to [0,1]
    ndata = (data - stats['min']) / (stats['max'] - stats['min'])
    # normalize to [-1, 1]
    ndata = ndata * 2 - 1
    return ndata

def unnormalize_data(ndata, stats):
    ndata = (ndata + 1) / 2
    data = ndata * (stats['max'] - stats['min']) + stats['min']
    return data

def get_delta(actions):       # (0,0)->first action point, first action point->second action point, ...
    # append zeros to first action
    ex_actions = np.concatenate([np.zeros((actions.shape[0],1,actions.shape[-1])), actions], axis=1)
    delta = ex_actions[:,1:] - ex_actions[:,:-1]
    return delta

def get_action(diffusion_output, action_stats=ACTION_STATS):
    # diffusion_output: (B, 2*T+1, 1)
    # return: (B, T-1)
    device = diffusion_output.device
    ndeltas = diffusion_output
    ndeltas = ndeltas.reshape(ndeltas.shape[0], -1, 2)
    ndeltas = to_numpy(ndeltas)
    ndeltas = unnormalize_data(ndeltas, action_stats)
    actions = np.cumsum(ndeltas, axis=1)
    return from_numpy(actions).to(device)

def model_output(
    model: nn.Module,
    noise_scheduler: DDPMScheduler,
    batch_obs_images: torch.Tensor,
    # batch_floorplan_images: torch.Tensor,
    pred_horizon: int,
    # action_dim: int,
    num_samples: int,
    device: torch.device,
):
    batch_obs_images = batch_obs_images.to(device) 
    # batch_obs_images = batch_image_transform(batch_obs_images, input_size=518)

    obsfloorplan_cond = model("vision_encoder", obs_img=batch_obs_images)
    obsfloorplan_cond_fused = obsfloorplan_cond.repeat_interleave(num_samples, dim=0)

    # initialize action from Gaussian noise
    noisy_diffusion_output = torch.randn(
        (len(obsfloorplan_cond_fused), pred_horizon), device=device)
    diffusion_output = noisy_diffusion_output

    for k in noise_scheduler.timesteps[:]:
        # predict noise
        noise_pred = model(
            "noise_pred_net",
            sample=diffusion_output,
            timestep=k.unsqueeze(-1).repeat(diffusion_output.shape[0]).to(device),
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
    device = normalized_actions.device
    ndata_np = to_numpy(normalized_actions)
    data_np = unnormalize_data(ndata_np, RAY_STATS)
    actions = from_numpy(data_np).to(device)
    

    return {
        'actions': actions,
        'obsfloorplan_cond': obsfloorplan_cond,
        # 'pos_ori': pos_ori
    }

def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()

def from_numpy(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).float()

def visualize_diffusion_action_distribution(
    ema_model: nn.Module,
    noise_scheduler: DDPMScheduler,
    batch_obs_images: torch.Tensor,
    batch_floorplan_images: torch.Tensor,
    batch_viz_obs_images: torch.Tensor,
    batch_viz_floorplan_images: torch.Tensor,
    wh_tensor: torch.Tensor,
    batch_pose_label: torch.Tensor,
    device: torch.device,
    type: str,
    project_folder: str,
    epoch: int,
    num_images_log: int,
    num_samples: int = 30,
    use_wandb: bool = True,
):
    """Plot samples from the exploration model."""

    visualize_path = os.path.join(
        project_folder,
        "visualize",
        type,
        f"epoch{epoch}",
        "action_sampling_prediction",
    )
    if not os.path.isdir(visualize_path):
        os.makedirs(visualize_path)

    max_batch_size = batch_obs_images.shape[0]
    num_images_log = min(num_images_log, batch_obs_images.shape[0], batch_floorplan_images.shape[0], batch_pose_label.shape[0])
    batch_obs_images = batch_obs_images[:num_images_log]
    batch_floorplan_images = batch_floorplan_images[:num_images_log]
    batch_pose_label = batch_pose_label[:num_images_log]
    wandb_list = []

    pred_horizon = 1
    action_dim = batch_pose_label.shape[2]

    # split into batches
    batch_obs_images_list = torch.split(batch_obs_images, max_batch_size, dim=0)
    batch_floorplan_images_list = torch.split(batch_floorplan_images, max_batch_size, dim=0)
    actions_list = []
    # distances_list = []

    for obs, floorplan in zip(batch_obs_images_list, batch_floorplan_images_list):
        model_output_dict = model_output(
            ema_model,
            noise_scheduler,
            obs,
            floorplan,
            pred_horizon,
            action_dim,
            num_samples,
            device,
        )
        actions_list.append(to_numpy(model_output_dict['actions'])) # local, waypoints metric
        # distances_list.append(to_numpy(model_output_dict['distance']))

    # concatenate
    actions_list = np.concatenate(actions_list, axis=0)
    # distances_list = np.concatenate(distances_list, axis=0)

    # split into actions per observation
    actions_list = np.split(actions_list, num_images_log, axis=0)
    # distances_list = np.split(distances_list, num_images_log, axis=0)
    # distances_avg = [np.mean(dist) for dist in distances_list]
    # distances_std = [np.std(dist) for dist in distances_list]
    assert len(actions_list) == num_images_log
    # np_distance_labels = to_numpy(batch_distance_labels)
    for i in range(num_images_log):
        fig, ax = plt.subplots(1, 3)
        actions = actions_list[i]
        action_label = to_numpy(batch_pose_label[i])
        traj_list = np.concatenate([
            actions,
            action_label[None],
        ], axis=0)
        traj_colors = ["green"] * len(actions) + ["red"]
        traj_alphas = [0.1] * len(actions) + [1.0]

        # make points numpy array of robot positions (0, 0) and goal positions
        # point_list = [np.array([0, 0]), to_numpy(batch_goal_pos_local[i])]
        # point_colors = ["green", "red"]
        # point_alphas = [1.0, 1.0]
        w = int(wh_tensor[i][0].item())
        h = int(wh_tensor[i][1].item())
        obs_image = to_numpy(batch_viz_obs_images[i])
        floorplan_image = to_numpy(TF.resize(batch_viz_floorplan_images[i], (w, h)))[0,:,:]

        l = np.min(np.where(floorplan_image < 1)[1]) // 5 * 5
        r = (np.max(np.where(floorplan_image < 1)[1]) // 5 + 1) * 5
        t = np.min(np.where(floorplan_image < 1)[0]) // 5 * 5
        b = (np.max(np.where(floorplan_image < 1)[0]) // 5 + 1) * 5

        floorplan_image = floorplan_image[t:b, l:r].transpose(1, 0)

        # move channel to last dimension
        obs_image = np.moveaxis(obs_image, 0, -1)
        floorplan_image = np.moveaxis(floorplan_image, 0, -1)
        ax[0].imshow(floorplan_image)
        ax[1].imshow(obs_image)
        plot_trajs_and_points(
            ax[2],
            w,
            h,
            l,
            t,
            traj_list,
            # point_list,
            traj_colors,
            # point_colors,
            traj_labels=None,
            point_labels=None,
            traj_alphas=traj_alphas,
            # point_alphas=point_alphas,
            default_coloring=True,
        )

        # set title
        ax[0].set_title(f"diffusion action predictions")
        ax[1].set_title(f"observation")
        # ax[2].set_title(f"goal: label={np_distance_labels[i]} gc_dist={distances_avg[i]:.2f}±{distances_std[i]:.2f}")
        # str_text = f'goal_resized:{batch_goal_pos_resized[i].cpu().numpy()} curr_pos_resized:{batch_curr_pos_resized[i].cpu().numpy()} curr_ori_resized:{batch_curr_ori_resized[i].cpu().numpy()}'
        # fig.text(0, 0, str_text)
        
        # make the plot large
        fig.set_size_inches(18.5, 10.5)
        save_path = os.path.join(visualize_path, f"sample_{i}.png")
        plt.savefig(save_path)
        # wandb_list.append(wandb.Image(save_path))
        plt.close(fig)
    if len(wandb_list) > 0 and use_wandb:
        wandb.log({f"{type}_action_samples": wandb_list}, commit=False)

def plot_trajs_and_points(
    ax: plt.Axes,
    w: int,
    h: int,
    l: int,
    t: int,
    list_trajs: list,
    traj_colors: list = [CYAN, MAGENTA],
    traj_labels: Optional[list] = ["prediction", "ground truth"],
    point_labels: Optional[list] = ["robot", "goal"],
    traj_alphas: Optional[list] = None,
    # point_alphas: Optional[list] = None,
    default_coloring: bool = True,
):
    """
    Plot trajectories and points that could potentially have a yaw.

    Args:
        ax: matplotlib axis
        list_trajs: list of trajectories, each trajectory is a numpy array of shape (horizon, 2) 
        list_points: list of points, each point is a numpy array of shape (2,)
        traj_colors: list of colors for trajectories
        point_colors: list of colors for points
        traj_labels: list of labels for trajectories
        point_labels: list of labels for points
        traj_alphas: list of alphas for trajectories
        point_alphas: list of alphas for points
    """
    assert (
        len(list_trajs) <= len(traj_colors) or default_coloring
    ), "Not enough colors for trajectories"
    assert (
        traj_labels is None or len(list_trajs) == len(traj_labels) or default_coloring
    ), "Not enough labels for trajectories"
    for i, traj in enumerate(list_trajs):
        if traj_labels is None:
            ax.quiver(
                traj[:, 0] / 0.01 + w / 2 - l,
                traj[:, 1] / 0.01 + h / 2 - t,
                np.cos(traj[:, 2]),
                np.sin(traj[:, 2]),
                color=traj_colors[i],
                width=0.1,
                scale_units="inches",
                units="inches",
                scale=3,
                headwidth=1.2,
                headlength=1.2,
                headaxislength=0.6,
                minlength=0.1,
            )

    # put the legend below the plot
    if traj_labels is not None or point_labels is not None:
        ax.legend()
        ax.legend(bbox_to_anchor=(0.0, -0.5), loc="upper left", ncol=2)
    ax.set_aspect("equal", "box")