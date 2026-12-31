import numpy as np
import torch
from PIL import Image
import cv2
from typing import Tuple
import torch.nn.functional as F
from torchvision import models
import torchvision.transforms as transforms
from pytorch_grad_cam import GradCAM
import csv

def aggregate_attention(prompts, attention_store, res: int, from_where, is_cross: bool, select: int, is_cpu=True):
    out = []
    attention_maps = attention_store.get_average_attention()
    num_pixels = res ** 2
    for location in from_where:
        for item in attention_maps[f"{location}_{'cross' if is_cross else 'self'}"]:
            if item.shape[1] == num_pixels:
                cross_maps = item.reshape(len(prompts), -1, res, res, item.shape[-1])[select]
                out.append(cross_maps)
    out = torch.cat(out, dim=0)
    out = out.sum(0) / out.shape[0]
    return out.cpu() if is_cpu else out


def show_cross_attention(prompts, tokenizer, attention_store, res: int, from_where, select: int = 0, save_path=None):
    tokens = tokenizer.encode(prompts[select])
    decoder = tokenizer.decode
    attention_maps = aggregate_attention(prompts, attention_store, res, from_where, True, select)
    images = []
    for i in range(len(tokens)):
        image = attention_maps[:, :, i]
        image = 255 * image / image.max()
        image = image.unsqueeze(-1).expand(*image.shape, 3)
        image = image.detach().cpu().numpy().astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = cv2.applyColorMap(image, cv2.COLORMAP_BONE)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = np.array(Image.fromarray(image).resize((256, 256)))
        image = text_under_image(image, decoder(int(tokens[i])))
        images.append(image)
    view_images(np.stack(images, axis=0), save_path=save_path)


def show_self_attention_comp(prompts, attention_store, res: int, from_where,
                             max_com=7, select: int = 0, save_path=None):
    attention_maps = aggregate_attention(prompts, attention_store, res, from_where, False, select).numpy().reshape(
        (res ** 2, res ** 2))
    u, s, vh = np.linalg.svd(attention_maps - np.mean(attention_maps, axis=1, keepdims=True))
    images = []
    for i in range(max_com):
        image = vh[i].reshape(res, res)
        image = image - image.min()
        image = 255 * image / image.max()
        image = np.repeat(np.expand_dims(image, axis=2), 3, axis=2).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = cv2.applyColorMap(image, cv2.COLORMAP_BONE)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = Image.fromarray(image).resize((256, 256))
        image = np.array(image)
        images.append(image)
    view_images(np.concatenate(images, axis=1), save_path=save_path)


def text_under_image(image: np.ndarray, text: str, text_color: Tuple[int, int, int] = (0, 0, 0)):
    h, w, c = image.shape
    offset = int(h * .2)
    img = np.ones((h + offset, w, c), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    img[:h] = image
    textsize = cv2.getTextSize(text, font, 1, 2)[0]
    text_x, text_y = (w - textsize[0]) // 2, h + offset - textsize[1] // 2
    cv2.putText(img, text, (text_x, text_y), font, 1, text_color, 2)
    return img
def load_ground_truth(csv_filename):
    image_id_list = []
    label_ori_list = []
    label_tar_list = []

    with open(csv_filename) as csvfile:
        reader = csv.DictReader(csvfile, delimiter=',')
        for row in reader:
            image_id_list.append( row['ImageId'] )
            label_ori_list.append( int(row['TrueLabel']) - 1 )
            label_tar_list.append( int(row['TargetClass']) - 1 )
            # if len(image_id_list)>=726:
            #     break


    return image_id_list,label_ori_list,label_tar_list

def view_images(images, num_rows=1, offset_ratio=0.02, save_path=None, show=False):
    if type(images) is list:
        num_empty = len(images) % num_rows
    elif images.ndim == 4:
        num_empty = images.shape[0] % num_rows
    else:
        images = [images]
        num_empty = 0

    empty_images = np.ones(images[0].shape, dtype=np.uint8) * 255
    images = [image.astype(np.uint8) for image in images] + [empty_images] * num_empty
    num_items = len(images)

    h, w, c = images[0].shape
    offset = int(h * offset_ratio)
    num_cols = num_items // num_rows
    image_ = np.ones((h * num_rows + offset * (num_rows - 1),
                      w * num_cols + offset * (num_cols - 1), 3), dtype=np.uint8) * 255
    for i in range(num_rows):
        for j in range(num_cols):
            image_[i * (h + offset): i * (h + offset) + h:, j * (w + offset): j * (w + offset) + w] = images[
                i * num_cols + j]

    pil_img = Image.fromarray(image_)
    if show:
        pil_img.show()
    if save_path is not None:
        pil_img.save(save_path)

def get_feature(init_image,label, device,dataset_name):
    #from pytorch_grad_cam import GradCAM
    #from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    # print(image.shape)
    #from torchvision.models import resnet50
    if dataset_name == "imagenet_compatible":
        I2F = torch.load('./I2Fnet_700.pth', map_location=torch.device(device))
    elif dataset_name == "cub_200_2011":
        I2F = torch.load('./I2Fnet_cub_700.pth', map_location=torch.device(device))
    elif dataset_name == "standford_car":
        I2F = torch.load('./I2Fnet_car_700.pth', map_location=torch.device(device))
    else:
        raise NotImplementedError

    # I2P = torch.load('/home/hanshaojie/anaconda3/envs/LFMAEnv/DiffAttack-main/I2Pnet_700.pth', map_location=torch.device(device))
    I2F.to(device) # 将模型移动到设备上
    # trn = transforms.Compose([transforms.ToTensor(),])
    I2F.eval() # 切换到评估模式
    with torch.no_grad():
        img = init_image.to(device)
        f = I2F(img)
     #   res50 = resnet50(pretrained=True)
    
    #target_layers = [res50.layer4[-1]]#如果传入多个layer，cam输出结果将会取均值
    #with GradCAM(model=res50, target_layers=target_layers) as cam:
        #targets = [ClassifierOutputTarget(label)]
        #targets = torch.tensor(targets,dtype=torch.int32).to(device) #指定查看class_num为386的热力图
        #init_image = init_image.to("cpu")
      #  grayscale_cams = cam(input_tensor=init_image, targets=None)#targets=None 自动调用概率最大的类别显示
     #   binary_cam = (grayscale_cams[0] > 0.4).astype(int)

    #return o.cpu()*binary_cam
    return f

def gradcam_and_crop(image, device='cpu', threshold=0.5):
    trn = transforms.Compose([transforms.ToTensor(),])
    input_tensor = trn(image)
    # print("input_tensor")
    # print(input_tensor.shape)
    input_tensor = input_tensor.unsqueeze(0)
    input_tensor.requires_grad = True
    model = models.resnet50(pretrained=True).to(device).eval()
    target_layer = [model.layer4]
    # 创建 GradCAM 对象
    cam = GradCAM(model=model, target_layers=target_layer)

    input_tensor = input_tensor.to(device)
    
    cropped_images = []

    for i in range(input_tensor.shape[0]):
        # 计算 GradCAM
        grayscale_cam = cam(input_tensor[i].unsqueeze(0), targets=None)
        grayscale_cam = torch.Tensor(grayscale_cam)
        grayscale_cam = grayscale_cam.cpu() 
        grayscale_cam_normalized = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min())

        # binary_map = (grayscale_cam_normalized > threshold).float()  # "HAR"
        binary_map = get_binary_map("AAR", grayscale_cam_normalized, threshold)

         # 将 CUDA tensor 转移到 CPU 上进行处理
        binary_map = binary_map.cpu()
        # 获取关键区域的坐标
        rows, cols = np.where(binary_map.squeeze(0).numpy() == 1)  
        min_row, max_row = rows.min(), rows.max()  
        min_col, max_col = cols.min(), cols.max()  

        # 裁剪关键区域
        key_region = input_tensor[i][:, min_row:max_row+1, min_col:max_col+1]
        key_region = key_region.unsqueeze(0)
        
        # 缩放至原图像大小
        output_image = F.interpolate(key_region, size=(input_tensor.shape[-2], input_tensor.shape[-1]), mode='bilinear', align_corners=False)
        # print(output_image.shape)
        
        cropped_images.append(output_image)
        cropped_images = torch.cat(cropped_images, dim=0)
        cropped_images = cropped_images.squeeze(0)
        local_image = tensor_to_image(cropped_images)

    return local_image
def get_binary_map(method, grayscale_cam_normalized, threshold=0.5):
    if method == "HAR":
        binary_map = (grayscale_cam_normalized > threshold).float()  
    elif method =="LAR":
        binary_map = (grayscale_cam_normalized < threshold).float()  
    elif method =="CAR":
        # 计算 a
        a = max(threshold - 0.5, 0)
        b = min(threshold + 0.5, 1)
        binary_map = ((a < grayscale_cam_normalized) & (grayscale_cam_normalized < b)).float()
    elif method == "MAR":
        # 计算所有数据的均值
        mean_value = grayscale_cam_normalized.mean()
        binary_map = np.abs(grayscale_cam_normalized-mean_value)>0.5
    elif method == "AAR":
        # 计算所有数据的个数    自适应
        total_count = grayscale_cam_normalized.numel()
        # 计算大于 0.5 的数据个数
        greater_than_half_count = (grayscale_cam_normalized > 0.5).sum().item()
        binary_map = grayscale_cam_normalized > float(greater_than_half_count)/total_count
    elif method == "AMAR":
        # 计算所有数据的个数    自适应均值
        total_count = grayscale_cam_normalized.numel()
        # 计算所有数据的均值
        mean_value = grayscale_cam_normalized.mean()
        # 计算大于 mean_value 的数据个数
        greater_than_half_count = (grayscale_cam_normalized > mean_value).sum().item()
        binary_map = grayscale_cam_normalized > float(greater_than_half_count)/total_count

    return binary_map

# 创建一个转换函数，用于反归一化和转换为 PIL 图像
def tensor_to_image(tensor):
    # 反归一化操作，如果有归一化则需要根据你的具体情况调整
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    tensor = tensor.squeeze().detach().cpu().numpy()  # 去除单张图像维度，转为numpy数组
    tensor = tensor.transpose(1, 2, 0)  # 将通道维度调整到最后，以便于正确处理图像
    
    # 反归一化
    tensor = std * tensor + mean
    tensor = np.clip(tensor, 0, 1)  # 将值限制在 [0, 1] 之间
    
    # 转换为 PIL 图像
    image = Image.fromarray((tensor * 255).astype(np.uint8))
    return image

def gradcam_and_binary(image, device='cpu', threshold=0.5):
    trn = transforms.Compose([transforms.ToTensor(),])
    input_tensor = trn(image)
    # print("input_tensor")
    # print(input_tensor.shape)
    input_tensor = input_tensor.unsqueeze(0)
    input_tensor.requires_grad = True
    model = models.resnet50(pretrained=True).to(device).eval()
    target_layer = [model.layer4]
    # 创建 GradCAM 对象
    cam = GradCAM(model=model, target_layers=target_layer)

    input_tensor = input_tensor.to(device)

    for i in range(input_tensor.shape[0]):
        # 计算 GradCAM
        grayscale_cam = cam(input_tensor[i].unsqueeze(0), targets=None)
        grayscale_cam = torch.Tensor(grayscale_cam)
        grayscale_cam = grayscale_cam.cpu() 
        grayscale_cam_normalized = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min())

        binary_map = get_binary_map("AMAR", grayscale_cam_normalized)
    
    return binary_map.unsqueeze(0)
