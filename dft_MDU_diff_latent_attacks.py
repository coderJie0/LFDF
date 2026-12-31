import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torch import optim
from AdaptiveAdamW import AdaptiveAdamW
from utils import view_images, aggregate_attention 
from utils import gradcam_and_crop, get_feature
from distances import LpDistance
import other_attacks
import random
from torchvision.transforms import ToPILImage
import torchvision
def deprocess(tensor, res=512):
    # 1. 将 [-1, 1] 归一化回 [0, 1]
    tensor = (tensor + 1.0) / 2.0

    # 2. 将 PyTorch 张量转换为 NumPy 数组
    tensor = tensor.squeeze().cpu().numpy()  # 移除批处理维度并将其转回 NumPy 数组

    # 3. 将通道维度移到最后
    tensor = tensor.transpose(1, 2, 0)

    # 4. 将图像值从 [0, 1] 映射回 [0, 255]
    tensor = (tensor * 255.0).clip(0, 255).astype(np.uint8)

    # 5. 将 NumPy 数组转换回 PIL 图像
    image = Image.fromarray(tensor)

    # 6. 将图像调整回原始大小
    image = image.resize((res, res), Image.LANCZOS)
    
    return image
def preprocess(image, res=512):
    image = image.resize((res, res), resample=Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)[:, :3, :, :].to(device)
    return 2.0 * image - 1.0


def encoder(image, model, res=512):
    generator = torch.Generator().manual_seed(8888)
    image = preprocess(image, res)
    gpu_generator = torch.Generator(device=image.device)
    gpu_generator.manual_seed(generator.initial_seed())
    return 0.18215 * model.vae.encode(image).latent_dist.sample(generator=gpu_generator)


@torch.no_grad()
def ddim_reverse_sample(image, prompt, model, num_inference_steps: int = 20, guidance_scale: float = 2.5,
                        res=512):
    """
            ==========================================
            ============ DDIM Inversion ==============
            ==========================================
    """
    batch_size = 1

    max_length = 77
    uncond_input = model.tokenizer(
        [""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt"
    )
    uncond_embeddings = model.text_encoder(uncond_input.input_ids.to(model.device))[0]

    text_input = model.tokenizer(
        prompt[0],
        padding="max_length",
        max_length=model.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = model.text_encoder(text_input.input_ids.to(model.device))[0]

    context = [uncond_embeddings, text_embeddings]
    context = torch.cat(context)

    model.scheduler.set_timesteps(num_inference_steps)
    # print("model.scheduler.timesteps:")
    # print(model.scheduler.timesteps)
    # tensor([951, 901, 851, 801, 751, 701, 651, 601, 551, 501, 451, 401, 351, 301, 251, 201, 151, 101,  51,   1])

    latents = encoder(image, model, res=res)
    timesteps = model.scheduler.timesteps.flip(0) # 顺序反转

    all_latents = [latents]

    #  Not inverse the last step, as the alpha_bar_next will be set to 0 which is not aligned to its real value (~0.003)
    #  and this will lead to a bad result.
    for t in tqdm(timesteps[:-1], desc="DDIM_inverse"): # 
        # print("DDIM_inverse当前t:")
        # print(t)
        latents_input = torch.cat([latents] * 2)
        noise_pred = model.unet(latents_input, t, encoder_hidden_states=context)["sample"]

        noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond) 

        next_timestep = t + model.scheduler.config.num_train_timesteps // model.scheduler.num_inference_steps
        alpha_bar_next = model.scheduler.alphas_cumprod[next_timestep] \
            if next_timestep <= model.scheduler.config.num_train_timesteps else torch.tensor(0.0)

        "leverage reversed_x0"
        reverse_x0 = (1 / torch.sqrt(model.scheduler.alphas_cumprod[t]) * (
                latents - noise_pred * torch.sqrt(1 - model.scheduler.alphas_cumprod[t])))

        latents = reverse_x0 * torch.sqrt(alpha_bar_next) + torch.sqrt(1 - alpha_bar_next) * noise_pred

        all_latents.append(latents)

    #  all_latents[N] -> N: DDIM steps  (X_{T-1} ~ X_0)
    return latents, all_latents # 0、1、2、3、...19


def register_attention_control(model, controller):
    def ca_forward(self, place_in_unet):

        def forward(x, context=None):
            q = self.to_q(x)
            is_cross = context is not None
            context = context if is_cross else x
            k = self.to_k(context)
            v = self.to_v(context)
            q = self.reshape_heads_to_batch_dim(q)
            k = self.reshape_heads_to_batch_dim(k)
            v = self.reshape_heads_to_batch_dim(v)

            sim = torch.einsum("b i d, b j d -> b i j", q, k) * self.scale

            attn = sim.softmax(dim=-1)
            attn = controller(attn, is_cross, place_in_unet)
            out = torch.einsum("b i j, b j d -> b i d", attn, v)
            out = self.reshape_batch_dim_to_heads(out)

            out = self.to_out[0](out)
            out = self.to_out[1](out)
            return out

        return forward

    def register_recr(net_, count, place_in_unet):
        if net_.__class__.__name__ == 'CrossAttention':
            net_.forward = ca_forward(net_, place_in_unet)
            return count + 1
        elif hasattr(net_, 'children'):
            for net__ in net_.children():
                count = register_recr(net__, count, place_in_unet)
        return count

    cross_att_count = 0
    sub_nets = model.unet.named_children()
    for net in sub_nets:
        if "down" in net[0]:
            cross_att_count += register_recr(net[1], 0, "down")
        elif "up" in net[0]:
            cross_att_count += register_recr(net[1], 0, "up")
        elif "mid" in net[0]:
            cross_att_count += register_recr(net[1], 0, "mid")
    controller.num_att_layers = cross_att_count


def reset_attention_control(model):
    def ca_forward(self):
        def forward(x, context=None):
            q = self.to_q(x)
            is_cross = context is not None
            context = context if is_cross else x
            k = self.to_k(context)
            v = self.to_v(context)
            q = self.reshape_heads_to_batch_dim(q)
            k = self.reshape_heads_to_batch_dim(k)
            v = self.reshape_heads_to_batch_dim(v)

            sim = torch.einsum("b i d, b j d -> b i j", q, k) * self.scale

            attn = sim.softmax(dim=-1)
            out = torch.einsum("b i j, b j d -> b i d", attn, v)
            out = self.reshape_batch_dim_to_heads(out)

            out = self.to_out[0](out)
            out = self.to_out[1](out)
            return out

        return forward

    def register_recr(net_):
        if net_.__class__.__name__ == 'CrossAttention':
            net_.forward = ca_forward(net_)
        elif hasattr(net_, 'children'):
            for net__ in net_.children():
                register_recr(net__)

    sub_nets = model.unet.named_children()
    for net in sub_nets:
        if "down" in net[0]:
            register_recr(net[1])
        elif "up" in net[0]:
            register_recr(net[1])
        elif "mid" in net[0]:
            register_recr(net[1])


def init_latent(latent, model, height, width, batch_size):
    latents = latent.expand(batch_size, model.unet.in_channels, height // 8, width // 8).to(model.device)
    return latent, latents


def diffusion_step(model, latents, context, t, guidance_scale):
    latents_input = torch.cat([latents] * 2)
    noise_pred = model.unet(latents_input, t, encoder_hidden_states=context)["sample"]
    noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
    latents = model.scheduler.step(noise_pred, t, latents)["prev_sample"]
    return latents


def latent2image(vae, latents):
    latents = 1 / 0.18215 * latents
    image = vae.decode(latents)['sample']
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).numpy()
    image = (image * 255).astype(np.uint8)
    return image

device="cuda:0"

#from dct import dct_2d, idct_2d
import torch.nn.functional as F
from torchvision import transforms as T


def save_dft_frequency_as_png(dft_tensor, filename):
    """
    将DFT频域信息保存为PNG文件
    
    Args:
        dft_tensor: DFT变换后的张量
        filename: 保存的文件名
    """
    # 确保输入是tensor
    if not isinstance(dft_tensor, torch.Tensor):
        dft_tensor = torch.tensor(dft_tensor)
    
    # 转换为numpy数组
    dft_np = dft_tensor.cpu().detach().numpy()
    
    # 处理不同维度的张量
    if len(dft_np.shape) == 3:  # [C, H, W] - 多通道
        # 取第一个通道
        dft_np = dft_np[0]
    elif len(dft_np.shape) == 2:  # [H, W] - 单通道
        pass
    else:
        raise ValueError(f"不支持的张量维度: {dft_tensor.shape}")
    
    # 对DFT系数进行对数缩放以增强可视化效果
    # 添加小常数避免log(0)
    log_dft = np.log(np.abs(dft_np) + 1e-8)
    
    # 归一化到[0,1]范围
    log_dft = (log_dft - log_dft.min()) / (log_dft.max() - log_dft.min() + 1e-8)
    
    # 转换为0-255的uint8格式
    log_dft_uint8 = (log_dft * 255).astype(np.uint8)
    
    # 保存为PNG图像
    img = Image.fromarray(log_dft_uint8, mode='L')
    img.save(filename)
    #print(f"DFT频域信息已保存为: {filename}")

def generate_close_pair(diff):
    # 生成基准随机数 (范围0~1)
    base = torch.rand(1).item()
    
    # 生成差值 (0~0.1)
    delta = torch.rand(1).item() * diff
    
    # 确保一大一小
    a = base + delta
    b = base - delta
    
    # 处理边界溢出
    a = min(a, 1.0)
    b = max(b, 0.0)
    
    return (a, b) if a > b else (b, a)

@torch.enable_grad()
def diffattack(
        model,
        label,
        controller,
        num_inference_steps: int = 20,
        guidance_scale: float = 2.5,
        image=None,
        model_name="inception",
        save_path=r"C:\Users\PC\Desktop\output",
        res=224,
        start_step=15,
        iterations=30,
        verbose=True,
        topN=1,
        args=None
):
    if args.dataset_name == "imagenet_compatible":
        from dataset_caption import imagenet_label
    elif args.dataset_name == "cub_200_2011":
        from dataset_caption import CUB_label as imagenet_label
    elif args.dataset_name == "standford_car":
        from dataset_caption import stanfordCar_label as imagenet_label
    else:
        raise NotImplementedError

    label = torch.from_numpy(label).long().to(device)

    model.vae.requires_grad_(False)
    model.text_encoder.requires_grad_(False)
    model.unet.requires_grad_(False)

    classifier = other_attacks.model_selection(model_name).eval()
    classifier.requires_grad_(False)

    height = width = res

    # local_image = gradcam_and_crop(image)

    test_image = image.resize((height, height), resample=Image.LANCZOS)
    test_image = np.float32(test_image) / 255.0
    test_image = test_image[:, :, :3]
    test_image[:, :, ] -= (np.float32(0.485), np.float32(0.456), np.float32(0.406))
    test_image[:, :, ] /= (np.float32(0.229), np.float32(0.224), np.float32(0.225))
    test_image = test_image.transpose((2, 0, 1))
    test_image = torch.from_numpy(test_image).unsqueeze(0)



    pred = classifier(test_image.to(device))
    pred_accuracy_clean = (torch.argmax(pred, 1).detach() == label).sum().item() / len(label)
    print("\nAccuracy on benign examples: {}%".format(pred_accuracy_clean * 100))

    logit = torch.nn.Softmax()(pred)
    print("gt_label:", label[0].item(), "pred_label:", torch.argmax(pred, 1).detach().item(), "pred_clean_logit",
          logit[0, label[0]].item())

    _, pred_labels = pred.topk(topN, largest=True, sorted=True)

    target_prompt = " ".join([imagenet_label.refined_Label[label.item()] for i in range(1, topN)]) # 为空
    prompt = [imagenet_label.refined_Label[label.item()] + " " + target_prompt] * 2
    print("prompt generate: ", prompt[0], "\tlabels: ", pred_labels.cpu().numpy().tolist())

    true_label = model.tokenizer.encode(imagenet_label.refined_Label[label.item()])
    target_label = model.tokenizer.encode(target_prompt)
    print("decoder: ", true_label, target_label)

    """
            ==========================================
            ============ DDIM Inversion ==============
            === Details please refer to Appendix B ===
            ==========================================
    """

    # 1 ----------------------------------------------
    def get_random_label(label, imagenet_label):
        # 获取所有可能的索引
        all_indices = list(imagenet_label.keys())
        # 移除指定的label索引
        all_indices.remove(label.item())
        # 随机选择一个非label的索引
        random_index = random.choice(all_indices)
        # 返回对应的值
        return imagenet_label[random_index],random_index
    def tensor_to_pil(tensor, denormalize=True):
        """
        将PyTorch张量转换为PIL图像
        :param tensor: 输入张量，形状为(C, H, W)
        :param denormalize: 是否反归一化（默认True）
        :return: PIL图像对象
        """
        # 检查输入形状
        if tensor.ndim != 3:
            raise ValueError("输入张量必须为3维(C, H, W)")
        
        # 反归一化（可选）
        if denormalize:
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])
            tensor = tensor * std[:, None, None] + mean[:, None, None]
        
        # 转换为PIL图像
        pil_image = torchvision.transforms.ToPILImage()(tensor)
        return pil_image
    # other_label = 0
    # other_prompt, other_label = get_random_label(label, imagenet_label.refined_Label)
    # other_img_prompt = [other_prompt]*2
    
    # other_img = model(other_img_prompt[0],height=304, width=304, guidance_scale=7.5).images[0]

    # other_img = other_img.resize((height, height), resample=Image.LANCZOS)
    # other_img.save(save_path + "_other_image.png")
    # other_test_image = np.float32(other_img) / 255.0
    # other_test_image = other_test_image[:, :, :3]
    # other_test_image[:, :, ] -= (np.float32(0.485), np.float32(0.456), np.float32(0.406))
    # other_test_image[:, :, ] /= (np.float32(0.229), np.float32(0.224), np.float32(0.225))
    # other_test_image = other_test_image.transpose((2, 0, 1))
    # other_test_image = torch.from_numpy(other_test_image).unsqueeze(0)
    

    # other_pred = classifier(other_test_image.to(device))
    # _, other_pred_labels = other_pred.topk(topN, largest=True, sorted=True)
    # print("other prompt generate: ", other_img_prompt[0], "\tlabels: ", other_pred_labels.cpu().numpy().tolist())
    #print("other_label", other_label)
    #print("label", label)

    latent, inversion_latents = ddim_reverse_sample(image, prompt, model,
                                                    num_inference_steps,
                                                    0, res=height)# 0、1，2，3.。。
    inversion_latents = inversion_latents[::-1] # 颠倒顺序   19、18、17、16。。

    init_prompt = [prompt[0]]
    batch_size = len(init_prompt)
    latent = inversion_latents[start_step - 1]# 5

    """
            ===============================================================================
            === Good initial reconstruction by optimizing the unconditional embeddings ====
            ======================= Details please refer to Section 3.4 ===================
            ===============================================================================
    """
    max_length = 77
    uncond_input = model.tokenizer(
        [""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt"
    )

    uncond_embeddings = model.text_encoder(uncond_input.input_ids.to(model.device))[0]

    text_input = model.tokenizer(
        init_prompt,
        padding="max_length",
        max_length=model.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = model.text_encoder(text_input.input_ids.to(model.device))[0]




    all_uncond_emb = []
    latent, latents = init_latent(latent, model, height, width, batch_size)

    uncond_embeddings.requires_grad_(True)
    optimizer = optim.AdamW([uncond_embeddings], lr=1e-1)
    loss_func = torch.nn.MSELoss()

    context = torch.cat([uncond_embeddings, text_embeddings])

    #  The DDIM should begin from 1, as the inversion cannot access X_T but only X_{T-1}
    for ind, t in enumerate(tqdm(model.scheduler.timesteps[1 + start_step - 1:], desc="Optimize_uncond_embed")):
        for _ in range(10 + 2 * ind):
            out_latents = diffusion_step(model, latents, context, t, guidance_scale)
            optimizer.zero_grad()
            loss = loss_func(out_latents, inversion_latents[start_step - 1 + ind + 1])
            loss.backward()
            optimizer.step()

            context = [uncond_embeddings, text_embeddings]
            context = torch.cat(context)


        with torch.no_grad():
            latents = diffusion_step(model, latents, context, t, guidance_scale).detach()
            all_uncond_emb.append(uncond_embeddings.detach().clone())

    """
            ==========================================
            ============ Latents Attack ==============
            ==== Details please refer to Section 3 ===
            ==========================================
    """

    uncond_embeddings.requires_grad_(False)

    register_attention_control(model, controller)

    batch_size = len(prompt)

    text_input = model.tokenizer(
        prompt,
        padding="max_length",
        max_length=model.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = model.text_encoder(text_input.input_ids.to(model.device))[0]
    context = [[torch.cat([all_uncond_emb[i]] * batch_size), text_embeddings] for i in range(len(all_uncond_emb))]
    context = [torch.cat(i) for i in context]
    original_latent = latent.clone()

    latent.requires_grad_(True)

    
    # 初始化可学习频域扰动（每步独立）
    temp_latents = torch.cat([original_latent, latent])

    temp_latents_fre = torch.fft.fft2(temp_latents[1:].to(dtype=torch.complex64))
    temp_latents_fre = torch.fft.fftshift(temp_latents_fre, dim=(-2,-1))
    magnitude = torch.abs(temp_latents_fre)      # 幅度谱（实数）
    # phase = torch.angle(temp_latents_fre)        # 相位谱（保留不变）
    
    perturbations = [torch.zeros_like(magnitude, requires_grad=True) for _ in model.scheduler.timesteps[1 + start_step - 1:]]
    #optimizer = optim.AdamW([latent, *perturbations], lr=1e-2)
    optimizer = optim.AdamW([latent], lr=1e-2)

    cross_entro = torch.nn.CrossEntropyLoss()
    init_image = preprocess(image, res)

    #  “Pseudo” Mask for better Imperceptibility, yet sacrifice the transferability. Details please refer to Appendix D.
    apply_mask = args.is_apply_mask
    hard_mask = args.is_hard_mask
    if apply_mask:
        init_mask = None
    else:
        init_mask = torch.ones([1, 1, *init_image.shape[-2:]]).to(device)

    pbar = tqdm(range(iterations), desc="Iterations")
    for iter, _ in enumerate(pbar):
        controller.loss = 0

        #  The DDIM should begin from 1, as the inversion cannot access X_T but only X_{T-1}
        controller.reset()
        latents = torch.cat([original_latent, latent])
        #latents_fre = dct_2d(latents)

        for ind, t in enumerate(model.scheduler.timesteps[1 + start_step - 1:]):
            latents = diffusion_step(model, latents, context[ind], t, guidance_scale) # 

            # latents_fre = dct_2d(latents)
            latents_fre = torch.fft.fft2(latents[1:].to(dtype=torch.complex64))
            latents_fre = torch.fft.fftshift(latents_fre, dim=(-2, -1))
            magnitude = torch.abs(latents_fre)      # 幅度谱（实数）
            phase = torch.angle(latents_fre)        # 相位谱（保留不变）

            #latents_fre = latents_fre + perturbations[ind] * args.beta
            
            if ind == len(model.scheduler.timesteps[1 + start_step - 1:]) - 1:
                test = latent2image(model.vae, latents.detach())
                # 查看效果
                pertur = test[1:].astype(np.float32) / 255 * init_mask.squeeze().unsqueeze(-1).cpu().numpy() + (
                       1 - init_mask.squeeze().unsqueeze(-1).cpu().numpy())
                view_images(pertur * 255, show=False, save_path=save_path + "_latent_image.png")
                save_dft_frequency_as_png(magnitude[0], save_path + "_latent_fre_image.png")
                torchvision.utils.save_image(perturbations[ind].real, save_path + "_learnable_perturbation.png")
            
            magnitude_perturbed = magnitude + perturbations[ind] * args.beta*((iterations-(iter+1))/iterations + args.gamma)
            
            # print(f"这是{perturbations[ind]}")

            # 重构复数：幅度 * exp(1j * 相位)
            latents_fre_perturbed = magnitude_perturbed * torch.exp(1j * phase)
            latents1 = torch.fft.ifftshift(latents_fre_perturbed, dim=(-2, -1))
            latents[1:] = torch.fft.ifft2(latents1).real
            # latents = idct_2d(latents_fre)
            
        # before_attention_map = aggregate_attention(prompt, controller, args.res // 32, ("up", "down"), True, 0, is_cpu=False)
        # after_attention_map = aggregate_attention(prompt, controller, args.res // 32, ("up", "down"), True, 1, is_cpu=False)

        # before_true_label_attention_map = before_attention_map[:, :, 1: len(true_label) - 1]

        # after_true_label_attention_map = after_attention_map[:, :, 1: len(true_label) - 1]

        # if init_mask is None:
        #     init_mask = torch.nn.functional.interpolate((before_true_label_attention_map.detach().clone().mean(
        #         -1) / before_true_label_attention_map.detach().clone().mean(-1).max()).unsqueeze(0).unsqueeze(0),
        #                                                 init_image.shape[-2:], mode="bilinear").clamp(0, 1)
        #     if hard_mask:
        #         init_mask = init_mask.gt(0.5).float()
        init_out_image = model.vae.decode(1 / 0.18215 * latents)['sample'][1:] * init_mask + (
                1 - init_mask) * init_image

        out_image = (init_out_image / 2 + 0.5).clamp(0, 1)
        out_image = out_image.permute(0, 2, 3, 1)
        mean = torch.as_tensor([0.485, 0.456, 0.406], dtype=out_image.dtype, device=out_image.device)
        std = torch.as_tensor([0.229, 0.224, 0.225], dtype=out_image.dtype, device=out_image.device)
        out_image = out_image[:, :, :].sub(mean).div(std)
        out_image = out_image.permute(0, 3, 1, 2)

        # For datasets like CUB, Standford Car, the logit should be divided by 10, or there will be gradient Vanishing.
        if args.dataset_name != "imagenet_compatible":
            pred = classifier(out_image) / 10
        else:
            pred = classifier(out_image)

        attack_loss = - cross_entro(pred, label) * args.attack_loss_weight
        #print("other_label:",other_label)
        # semantic_loss = cross_entro(pred, torch.tensor([other_label], device='cuda:0')) * args.semantic_loss_weight # lambda
        

        # “Deceive” Strong Diffusion Model. Details please refer to Section 3.3
        # variance_cross_attn_loss = after_true_label_attention_map.var() * args.cross_attn_loss_weight

        # print(iter)
        self_attn_loss = controller.loss * args.self_attn_loss_weight             # original loss strategy

        loss = attack_loss

        if verbose:
            pbar.set_postfix_str(
                f"attack_loss: {attack_loss.item():.5f} "
                # f"semantic_loss: {semantic_loss.item():.5f} "
                # f"variance_cross_attn_loss: {variance_cross_attn_loss.item():.5f} "
                f"self_attn_loss: {self_attn_loss.item():.5f} "
                f"loss: {loss.item():.5f} "
                f"pred: {torch.argmax(pred, 1).detach().item()}"
                )

        optimizer.zero_grad()
        
        loss.backward()
        # 自定义更新可学习扰动
        with torch.no_grad():
            for i, perturb in enumerate(perturbations):
                # perturbation -= 0.01 * perturbation.grad
                perturbations[i] = (perturb - perturb.grad).detach().requires_grad_(True)
        
        # 检查perturbations是否更新
        # print(f"第{iter}次迭代")
        # print(len(perturbations))
        # for i, perturb in enumerate(perturbations):
        #     print(f"第{i}个")
        #     print(perturb)
        #     if perturb.grad is not None:
        #         print(f"perturbations[{i}] updated: {torch.norm(perturb.grad)}")
        #     else:
        #         print(f"perturbations[{i}] not updated")
        # 清零梯度
        for perturb in perturbations:
            if perturb.grad is not None:
                perturb.grad.zero_()
        

        
        optimizer.step()

    with torch.no_grad():
        controller.loss = 0
        controller.reset()

        latents = torch.cat([original_latent, latent])

        for ind, t in enumerate(model.scheduler.timesteps[1 + start_step - 1:]):
            latents = diffusion_step(model, latents, context[ind], t, guidance_scale) # 
            
            #latents_fre = dct_2d(latents)
            latents_fre = torch.fft.fft2(latents[1:].to(dtype=torch.complex64))
            latents_fre = torch.fft.fftshift(latents_fre, dim=(-2, -1))
            magnitude = torch.abs(latents_fre)      # 幅度谱（实数）
            phase = torch.angle(latents_fre)        # 相位谱（保留不变）
            
            magnitude_perturbed = magnitude + perturbations[ind] * args.beta*((iterations-(iter+1))/iterations + args.gamma)


            #latents = idct_2d(latents_fre)
            # 重构复数：幅度 * exp(1j * 相位)
            latents_fre_perturbed = magnitude_perturbed * torch.exp(1j * phase)
            latents1 = torch.fft.ifftshift(latents_fre_perturbed, dim=(-2, -1))
            latents[1:] = torch.fft.ifft2(latents1).real
            

    out_image = model.vae.decode(1 / 0.18215 * latents.detach())['sample'][1:] * init_mask + (
            1 - init_mask) * init_image
    out_image = (out_image / 2 + 0.5).clamp(0, 1)

    out_image = out_image.permute(0, 2, 3, 1)
    mean = torch.as_tensor([0.485, 0.456, 0.406], dtype=out_image.dtype, device=out_image.device)
    std = torch.as_tensor([0.229, 0.224, 0.225], dtype=out_image.dtype, device=out_image.device)
    out_image = out_image[:, :, :].sub(mean).div(std)
    out_image = out_image.permute(0, 3, 1, 2)

    pred = classifier(out_image)
    pred_label = torch.argmax(pred, 1).detach()
    pred_accuracy = (torch.argmax(pred, 1).detach() == label).sum().item() / len(label)
    print("Accuracy on adversarial examples: {}%".format(pred_accuracy * 100))

    logit = torch.nn.Softmax()(pred)
    print("after_pred:", pred_label, logit[0, pred_label[0]])
    print("after_true:", label, logit[0, label[0]])

    """
            ==========================================
            ============= Visualization ==============
            ==========================================
    """

    image = latent2image(model.vae, latents.detach())

    real = (init_image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    perturbed = image[1:].astype(np.float32) / 255 * init_mask.squeeze().unsqueeze(-1).cpu().numpy() + (
            1 - init_mask.squeeze().unsqueeze(-1).cpu().numpy()) * real
    image = (perturbed * 255).astype(np.uint8)
    view_images(np.concatenate([real, perturbed]) * 255, show=False,
                save_path=save_path + "_diff_{}_image_{}.png".format(model_name,
                                                                     "ATKSuccess" if pred_accuracy == 0 else "Fail"))
    view_images(perturbed * 255, show=False, save_path=save_path + "_adv_image.png")

    L1 = LpDistance(1)
    L2 = LpDistance(2)
    Linf = LpDistance(float("inf"))

    print("L1: {}\tL2: {}\tLinf: {}".format(L1(real, perturbed), L2(real, perturbed), Linf(real, perturbed)))

    diff = perturbed - real
    diff = (diff - diff.min()) / (diff.max() - diff.min()) * 255

    view_images(diff.clip(0, 255), show=False,
                save_path=save_path + "_diff_relative.png")

    diff = (np.abs(perturbed - real) * 255).astype(np.uint8)
    view_images(diff.clip(0, 255), show=False,
                save_path=save_path + "_diff_absolute.png")
    

    reset_attention_control(model)

    # utils.show_cross_attention(prompt, model.tokenizer, controller, res=args.res // 32, from_where=("up", "down"),
    #                            save_path=r"{}_crossAttentionBefore.jpg".format(save_path))
    # utils.show_cross_attention(prompt, model.tokenizer, controller, res=args.res // 32, from_where=("up", "down"),
    #                            save_path=r"{}_crossAttentionAfter.jpg".format(save_path), select=1)
    # utils.show_self_attention_comp(prompt, controller, res=14, from_where=("up", "down"),
    #                                save_path=r"{}_selfAttentionBefore.jpg".format(save_path))
    # utils.show_self_attention_comp(prompt, controller, res=14, from_where=("up", "down"),
    #                                save_path=r"{}_selfAttentionAfter.jpg".format(save_path), select=1)

    return image[0], 0, 0
