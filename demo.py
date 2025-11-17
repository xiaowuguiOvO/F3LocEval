import os
import cv2
import numpy as np
import torch
import tqdm

# --- 项目原有模块导入 ---
from utils.generate_desdf import raycast_desdf
from modules.comp.comp_d_net_pl import comp_d_net_pl
from scipy.interpolate import griddata

# ==============================================================================
# ======================== 核心函数本地化及修正 ================================
# ==============================================================================

def localize(
    desdf: torch.tensor, rays: torch.tensor, orn_slice=36, return_np=True, lambd=40
):
    """
    Localize in the desdf according to the rays (patched version).
    """
    rays = torch.flip(rays, [0])
    O = desdf.shape[2]
    V = rays.shape[0]
    rays = rays.reshape((1, 1, -1))

    pad_front = V // 2
    pad_back = V - pad_front
    pad_desdf = torch.nn.functional.pad(desdf, [pad_front, pad_back], mode="circular")

    prob_vol = torch.stack(
        [
            -torch.norm(pad_desdf[:, :, i : i + V] - rays, p=1.0, dim=2)
            for i in range(O)
        ],
        dim=2,
    )
    prob_vol = torch.exp(prob_vol / lambd)

    prob_dist, orientations = torch.max(prob_vol, dim=2)

    # --- 核心修正 ---
    # 处理有多个等概率最大值的情况，确保只返回一个结果
    pred_y, pred_x = torch.where(prob_dist == prob_dist.max())
    if pred_y.shape[0] > 1:
        pred_y = pred_y[0].unsqueeze(0)
        pred_x = pred_x[0].unsqueeze(0)
    # --- 修正结束 ---

    orn = orientations[pred_y, pred_x]
    orn = orn / orn_slice * 2 * torch.pi
    pred = torch.cat((pred_x, pred_y, orn))
    
    if return_np:
        return (
            prob_vol.detach().cpu().numpy(),
            prob_dist.detach().cpu().numpy(),
            orientations.detach().cpu().numpy(),
            pred.detach().cpu().numpy(),
        )
    else:
        return (
            prob_vol.to(torch.float32).detach().cpu(),
            prob_dist.to(torch.float32).detach().cpu(),
            orientations.to(torch.float32).detach().cpu(),
            pred.to(torch.float32).detach().cpu(),
        )

def get_ray_from_depth(d, V=11, dv=10, a0=None, F_W=3 / 8):
    """
    Shoot the rays to the depths, from left to right
    """
    W = d.shape[0]
    angles = (np.arange(0, V) - np.arange(0, V).mean()) * dv / 180 * np.pi

    if a0 is None:
        w = np.tan(angles) * W * F_W + (W - 1) / 2
    else:
        w = np.tan(angles) * W * F_W + a0

    interp_d = griddata(np.arange(W).reshape(-1, 1), d, w, method="linear")
    rays = interp_d / np.cos(angles)

    return rays

# ==============================================================================
# ======================== 用户需要修改的参数 ====================================
# ==============================================================================

# 1. 您的黑白平面图 (.png), 可通行区域为白色(255), 墙壁为黑色(0)
FLOORPLAN_PATH = "demo_files/map.png"

# 2. 您机器人拍摄的RGB图像
RGB_IMAGE_PATH = "demo_files/00060.png"

# 3. 'comp.ckpt' 模型的路径
MODEL_CKPT_PATH = "./logs/comp.ckpt"

# 4. 中间文件和结果的输出目录
OUTPUT_DIR = "./demo_output"

# 5. 平面图的物理分辨率 (米/像素)
FLOORPLAN_RESOLUTION = 0.1

# 6. (可选) 机器人的真值位姿, 用于对比
# 格式为: [机器人x, 机器人y, 朝向参考点x, 朝向参考点y]
# 如果不需要绘制, 将其设置为 None
GROUND_TRUTH_POSE = [-0.400000,0.600000,-0.580000,0.360000]
 # 示例: 位于(250,300), 朝向Y轴负方向

# ==============================================================================
# ======================== DEMO 脚本核心逻辑 ====================================
# ==============================================================================

def generate_desdf_from_floorplan(floorplan_path, output_dir, resolution_m_per_px):
    """
    采用作者推荐的两步降采样工作流生成DESDF, 兼顾效率与精度。
    """
    desdf_path = os.path.join(output_dir, "desdf.npy")
    if os.path.exists(desdf_path):
        print(f"Author's workflow DESDF 文件已存在: {desdf_path}, 将直接加载。")
        desdf_data = np.load(desdf_path, allow_pickle=True).item()
        return desdf_data

    print(f"正在从 {floorplan_path} 按作者推荐流程生成 DESDF...")

    occ_map = cv2.imread(floorplan_path, cv2.IMREAD_GRAYSCALE)
    if occ_map is None:
        raise FileNotFoundError(f"无法读取平面图: {floorplan_path}")

    # --- 作者流程 Step 1: 预处理, 将地图尺寸减半 ---
    pre_downscale_factor = 2
    new_width = occ_map.shape[1] // pre_downscale_factor
    new_height = occ_map.shape[0] // pre_downscale_factor
    pre_downsampled_map = cv2.resize(occ_map, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
    pre_downsampled_resolution = resolution_m_per_px * pre_downscale_factor
    print(f"地图预处理: 尺寸减半, 分辨率变为 {pre_downsampled_resolution:.2f} m/pixel")
    # ---------------------------------------------

    # --- 作者流程 Step 2: 调用raycast, 内部再进行5倍降采样 ---
    final_desdf_resolution = 0.1
    desdf_3d = raycast_desdf(
        pre_downsampled_map,
        orn_slice=36,
        max_dist=10,  # 作者推荐值
        original_resolution=pre_downsampled_resolution, # 告知函数输入图的分辨率
        resolution=final_desdf_resolution  # 告知函数期望的输出分辨率
    )
    # ----------------------------------------------------

    desdf_data = {
        "desdf": desdf_3d,
        "t": 0, # 逻辑简化, 无裁剪
        "l": 0,
        "resolution": final_desdf_resolution # 保存最终DESDF的分辨率
    }

    print(f"DESDF 生成完毕, 保存至 {desdf_path}")
    np.save(desdf_path, desdf_data)

    return desdf_data

def preprocess_image(image_path, target_height=160, target_width=640):
    """
    加载并预处理单张RGB图像以适配模型输入。
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取RGB图像: {image_path}")

    img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)

    return img

def main():
    if not os.path.exists(FLOORPLAN_PATH) or not os.path.exists(RGB_IMAGE_PATH):
        print("错误: 请确保 FLOORPLAN_PATH 和 RGB_IMAGE_PATH 设置正确。")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    desdf_data = generate_desdf_from_floorplan(FLOORPLAN_PATH, OUTPUT_DIR, FLOORPLAN_RESOLUTION)
    desdf_tensor = torch.tensor(desdf_data["desdf"], dtype=torch.float32)

    ref_img_np = preprocess_image(RGB_IMAGE_PATH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"======= 使用设备 : {device} =======")

    print("正在加载 Comp 模型...")
    L, D, d_min, d_max, d_hyp, F_W = 3, 128, 0.1, 15.0, -0.2, 3 / 8
    from modules.mv.mv_depth_net_pl import mv_depth_net_pl
    from modules.mono.depth_net_pl import depth_net_pl

    comp_net = comp_d_net_pl.load_from_checkpoint(
        checkpoint_path=MODEL_CKPT_PATH,
        mv_net=mv_depth_net_pl(D=D, d_hyp=d_hyp).net,
        mono_net=depth_net_pl(d_min=d_min, d_max=d_max, d_hyp=d_hyp, D=D).encoder,
        L=L, d_min=d_min, d_max=d_max, d_hyp=d_hyp, D=D, F_W=F_W, use_pred=True,
    ).to(device)
    comp_net.eval()

    ref_img_tensor = torch.from_numpy(ref_img_np).unsqueeze(0).to(device)
    src_img_tensor = ref_img_tensor.repeat(L, 1, 1, 1).unsqueeze(0).to(device)
    ref_pose_tensor = torch.zeros(1, 3, device=device)
    src_pose_tensor = torch.zeros(1, L, 3, device=device)

    model_input = {
        "ref_img": ref_img_tensor, "src_img": src_img_tensor,
        "ref_pose": ref_pose_tensor, "src_pose": src_pose_tensor,
        "ref_mask": None, "src_mask": None,
    }

    print("正在执行模型推理和定位...")
    with torch.no_grad():
        pred_dict = comp_net.comp_d_net(model_input)
        pred_depths_np = pred_dict["d_comp"].squeeze(0).cpu().numpy()
        pred_rays = get_ray_from_depth(pred_depths_np)
        _, _, _, pose_pred_desdf = localize(
            desdf_tensor, torch.tensor(pred_rays, device="cpu")
        )

    print("----------- 定位结果 -----------")
    desdf_x, desdf_y, desdf_theta_rad = pose_pred_desdf
    
    # 预测坐标(desdf_x, desdf_y)是在最终0.1m/cell的DESDF栅格上的
    # 1. 将其转换为米: desdf_x * 0.1
    # 2. 将米转换为原始地图像素: (desdf_x * 0.1) / FLOORPLAN_RESOLUTION
    final_desdf_resolution = 0.1
    map_x = (desdf_x * final_desdf_resolution) / FLOORPLAN_RESOLUTION
    map_y = (desdf_y * final_desdf_resolution) / FLOORPLAN_RESOLUTION
    
    theta_deg = np.rad2deg(desdf_theta_rad)

    print(f"预测位姿 (原始平面图像素坐标系):")
    print(f"  x: {map_x:.2f} (pixels)")
    print(f"  y: {map_y:.2f} (pixels)")
    print(f"  朝向: {theta_deg:.2f} (度)")

    # 可视化
    floorplan_vis = cv2.imread(FLOORPLAN_PATH)
    h, w, _ = floorplan_vis.shape

    # --- 绘制Ground Truth位姿 (绿色) ---
    if GROUND_TRUTH_POSE is not None:
        # 将以米为单位、以地图中心为原点的GT坐标，转换为像素坐标
        gt_x_m, gt_y_m, gt_x1_m, gt_y1_m = GROUND_TRUTH_POSE
        
        gt_x_px = gt_x_m / FLOORPLAN_RESOLUTION + w / 2
        gt_y_px = gt_y_m / FLOORPLAN_RESOLUTION + h / 2
        gt_x1_px = gt_x1_m / FLOORPLAN_RESOLUTION + w / 2
        gt_y1_px = gt_y1_m / FLOORPLAN_RESOLUTION + h / 2

        cv2.circle(floorplan_vis, (int(gt_x_px), int(gt_y_px)), radius=7, color=(0, 255, 0), thickness=-1)
        cv2.line(floorplan_vis, (int(gt_x_px), int(gt_y_px)), (int(gt_x1_px), int(gt_y1_px)), color=(0, 255, 0), thickness=2)
    # ------------------------------------

    # 绘制预测位姿 (红色)
    cv2.circle(floorplan_vis, (int(map_x), int(map_y)), radius=5, color=(0, 0, 255), thickness=-1)
    end_point_x = int(map_x + 20 * np.cos(desdf_theta_rad))
    end_point_y = int(map_y - 20 * np.sin(desdf_theta_rad)) # y轴在图像坐标系中是向下的,所以用减法
    cv2.line(floorplan_vis, (int(map_x), int(map_y)), (end_point_x, end_point_y), color=(0, 0, 255), thickness=2)
    
    vis_path = os.path.join(OUTPUT_DIR, "localization_result.png")
    cv2.imwrite(vis_path, floorplan_vis)
    print(f"\n已将可视化结果保存至: {vis_path}")

if __name__ == "__main__":
    main()