import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from attentionControl import AttentionControlEdit

# import dft_DAU_diff_latent_attacks as diff_latent_attack
import dft_MDU_diff_latent_attacks as diff_latent_attack

# import dft_AdamW_diff_latent_attacks as diff_latent_attack
# import none_diff_latent_attacks as diff_latent_attack

#import qian_DAU_diff_latent_attacks as diff_latent_attack
# import qian_MDU_diff_latent_attacks as diff_latent_attack


# import dft_high_DAU_diff_latent_attacks as diff_latent_attack



from PIL import Image
import numpy as np
import os
import glob
from other_attacks import model_transfer
import random
import sys
from natsort import ns, natsorted
import argparse
import csv
import time
# from utils import load_ground_truth
parser = argparse.ArgumentParser()

# parser.add_argument('--save_dir', default="result/完善版/ImageNet/消融实验/DDIM反演步数/vgg-DAU-diffusion_steps=16-start_step=11", type=str,
# parser.add_argument('--save_dir', default="result/完善版/ImageNet/消融实验/攻击步数/vgg-DAU-diffusion_steps=20-start_step=19", type=str,
parser.add_argument('--save_dir', default="result/完善版/CUB-2011/对比实验/cubResnet50-MDU-beta=2.5-gamma=0.7", type=str,
                        help='Where to save the adversarial examples, and other results') # 

# 默认的LFDF设置
# DAU beta=6.5-gamma=0.83   MDU beta=2.5-gamma=0.83
# DAU beta=6.5-gamma=0.7   MDU beta=2.5-gamma=0.7
parser.add_argument('--beta',default=2.5,type=float,help='')   # 2 8 14 20 26
parser.add_argument('--gamma',default=0.7,type=float,help='') # 0.1 0.5 1.0 1.5 2.0 2.5
parser.add_argument('--base_lr', default=0.01, type=float, help='') # 

# parser.add_argument('--mask_size', default=26, type=int, help='') # 0 -> 28     2 8   14  20  26
# parser.add_argument('--low_or_high', default="low", type=str, help='') # low high

# parser.add_argument('--images_root', default="dataset/imagenet-compatible/images", type=str,  help='The clean images root directory')
parser.add_argument('--images_root', default="dataset/CUB_200_2011/images", type=str,  help='The clean images root directory')
# parser.add_argument('--images_root', default="dataset/Stanford_Car/images", type=str,  help='The clean images root directory')


# parser.add_argument('--label_path', default="dataset/imagenet-compatible/labels.txt", type=str,
parser.add_argument('--label_path', default="dataset/CUB_200_2011/labels.txt", type=str,
# parser.add_argument('--label_path', default="dataset/Stanford_Car/labels.txt", type=str,
                    help='The clean images labels.txt')

parser.add_argument('--is_test', default=False, type=bool, help='Whether to test the robustness of the generated adversarial examples')
parser.add_argument('--pretrained_diffusion_path', default="stabilityai/stable-diffusion-2-base", type=str, help='Change the path to `stabilityai/stable-diffusion-2-base` if want to use the pretrained model')

# 两个值要相差5，做消融，因为要保证5个反演步骤
parser.add_argument('--diffusion_steps', default=20, type=int, help='Total DDIM sampling steps') # 16 18 20 22 24  默认20
parser.add_argument('--start_step', default=15, type=int, help='Which DDIM step to start the attack') # 11 13 15 17 19  默认15
parser.add_argument('--iterations', default=30, type=int, help='Iterations of optimizing the adv_image')
parser.add_argument('--res', default=224, type=int, help='Input image resized resolution')

# parser.add_argument('--model_name', default="resnet", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="vgg", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="mobile", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="inception", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="convnext", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="swin", type=str, help='The surrogate model from which the adversarial examples are crafted')


parser.add_argument('--model_name', default="cubResnet50", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="cubSEResnet154", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="cubSEResnet101", type=str, help='The surrogate model from which the adversarial examples are crafted')

# parser.add_argument('--model_name', default="carResnet50", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="carSEResnet154", type=str, help='The surrogate model from which the adversarial examples are crafted')
# parser.add_argument('--model_name', default="carSEResnet101", type=str, help='The surrogate model from which the adversarial examples are crafted')


# parser.add_argument('--dataset_name', default="imagenet_compatible", type=str, choices=["imagenet_compatible", "cub_200_2011", "standford_car"], help='The dataset name for generating adversarial examples')
parser.add_argument('--dataset_name', default="cub_200_2011", type=str, choices=["imagenet_compatible", "cub_200_2011", "standford_car"], help='The dataset name for generating adversarial examples')
#parser.add_argument('--dataset_name', default="standford_car", type=str, choices=["imagenet_compatible", "cub_200_2011", "standford_car"], help='The dataset name for generating adversarial examples')

parser.add_argument('--is_apply_mask', default=False, type=bool, help='Whether to leverage pseudo mask for better imperceptibility (See Appendix D)')
parser.add_argument('--is_hard_mask', default=False, type=bool, help='Which type of mask to leverage (See Appendix D)')

# LFMA
parser.add_argument('--guidance', default=2.5, type=float, help='guidance scale of diffusion models')
parser.add_argument('--attack_loss_weight', default=1, type=int, help='attack loss weight factor')# 1
#parser.add_argument('--cross_attn_loss_weight', default=20000, type=int, help='cross attention loss weight factor')
parser.add_argument('--self_attn_loss_weight', default=500, type=int, help='self attention loss weight factor')

def seed_torch(seed=42):
    """For reproducibility"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


seed_torch(42)

device="cuda:0"
def run_diffusion_attack(image, label, diffusion_model, diffusion_steps, guidance=2.5,
                         self_replace_steps=1., save_dir=r"C:\Users\PC\Desktop\output", res=224,
                         model_name="inception", start_step=15, iterations=30, args=None):
    controller = AttentionControlEdit(diffusion_steps, self_replace_steps, args.res)

    adv_image, clean_acc, adv_acc = diff_latent_attack.diffattack(diffusion_model, label, controller,
                                                                  num_inference_steps=diffusion_steps,
                                                                  guidance_scale=guidance,
                                                                  image=image,
                                                                  save_path=save_dir, res=res, model_name=model_name,
                                                                  start_step=start_step,
                                                                  iterations=iterations, args=args)

    return adv_image, clean_acc, adv_acc


if __name__ == "__main__":
    args = parser.parse_args()
    assert args.res % 32 == 0 and args.res >= 96, "Please ensure the input resolution be a multiple of 32 and also >= 96."

    guidance = args.guidance
    diffusion_steps = args.diffusion_steps  # Total DDIM sampling steps.
    start_step = args.start_step  # Which DDIM step to start the attack.
    iterations = args.iterations  # Iterations of optimizing the adv_image.
    res = args.res  # Input image resized resolution.
    model_name = args.model_name  # The surrogate model from which the adversarial examples are crafted.

    if args.dataset_name == "imagenet_compatible":
        assert model_name not in ["cubResnet50", "cubSEResnet154", "cubSEResnet101", "carResnet50", "carSEResnet154",
                                  "carSEResnet101"], f"There is no pretrained weight of {model_name} for ImageNet-Compatible dataset."
    if args.dataset_name == "cub_200_2011":
        assert model_name in ["cubResnet50", "cubSEResnet154",
                              "cubSEResnet101"], f"There is no pretrained weight of {model_name} for CUB_200_2011 dataset."
    if args.dataset_name == "standford_car":
        assert model_name in ["carResnet50", "carSEResnet154",
                              "carSEResnet101"], f"There is no pretrained weight of {model_name} for Standford Cars dataset."

    save_dir = args.save_dir  # Where to save the adversarial examples, and other results.
    os.makedirs(save_dir, exist_ok=True)

    "If you set 'is_test' to True, please turn 'images_root' to the path of the output results' path."
    images_root = args.images_root  # The clean images' root directory.
    label_path = args.label_path  # The clean images' labels.txt.

    with open(label_path, "r") as f:
        label = []
        for i in f.readlines():
            label.append(int(i.rstrip()) - 1)  # The label number of the imagenet-compatible dataset starts from 1.
            # if len(label)>=884:
                # break
        label = np.array(label)
    #image_id_list,label,label_tar_list = load_ground_truth('./dataset/images.csv')
    #label = np.array(label)
    print(args.save_dir)
    print(vars(args))
    print(f"\n******Attack based on Diffusion, Attacked Dataset: {args.dataset_name}*********")
    adv_images = []
    images = []
    clean_all_acc = 0
    adv_all_acc = 0
    is_test = args.is_test  # Whether to test the robustness of the generated adversarial examples.

    if is_test:
        path=save_dir
        all_clean_images = glob.glob(os.path.join(path, "*originImage*"))
        all_clean_images = natsorted(all_clean_images, alg=ns.PATH)
        all_adv_images = glob.glob(os.path.join(path, "*adv_image*"))
        all_adv_images = natsorted(all_adv_images, alg=ns.PATH)
        for image_path, adv_image_path in zip(all_clean_images, all_adv_images):
            tmp_image = Image.open(image_path).convert('RGB')
            tmp_image = tmp_image.resize((res, res), resample=Image.LANCZOS)
            tmp_image = np.array(tmp_image).astype(np.float32) / 255.0
            tmp_image = tmp_image[None].transpose(0, 3, 1, 2)
            images.append(tmp_image)

            tmp_image = Image.open(adv_image_path).convert('RGB')
            tmp_image = tmp_image.resize((res, res), resample=Image.LANCZOS)
            tmp_image = np.array(tmp_image).astype(np.float32) / 255.0
            tmp_image = tmp_image[None].transpose(0, 3, 1, 2)
            adv_images.append(tmp_image)

        images = np.concatenate(images)
        adv_images = np.concatenate(adv_images)
        print(images.shape)
        print(adv_images.shape)
        print(len(label))

        """
                Test the robustness of the generated adversarial examples across a variety of normally trained models or
                adversarially trained models.
        """
        model_transfer(images, adv_images, label, res, save_path=save_dir, fid_path=images_root, args=args)

        sys.exit()



    

    # Change the path to "stabilityai/stable-diffusion-2-base" if you want to use the pretrained model.
    pretrained_diffusion_path = args.pretrained_diffusion_path

    ldm_stable = StableDiffusionPipeline.from_pretrained(pretrained_diffusion_path, local_files_only=True).to(device)
    ldm_stable.scheduler = DDIMScheduler.from_config(ldm_stable.scheduler.config)

    "Attack a subset images"
    all_images = glob.glob(os.path.join(images_root, "*"))
    all_images = natsorted(all_images, alg=ns.PATH)



    for ind, image_path in enumerate(all_images):
        print(f"处理第{ind}个图片。。。。。。")
        tmp_image = Image.open(image_path).convert('RGB')
        tmp_image.save(os.path.join(save_dir, str(ind).rjust(4, '0') + "_originImage.png"))

        start_time = time.time()

        adv_image, clean_acc, adv_acc = run_diffusion_attack(tmp_image, label[ind:ind + 1],
                                                             ldm_stable,
                                                             diffusion_steps, guidance=guidance,
                                                             res=res, model_name=model_name,
                                                             start_step=start_step,
                                                             iterations=iterations,
                                                             save_dir=os.path.join(save_dir,
                                                                                   str(ind).rjust(4, '0')), args=args)
        end_time = time.time()
        run_time = end_time - start_time
        print(f"执行时间: {run_time:.4f} 秒")

        adv_image = adv_image.astype(np.float32) / 255.0
        adv_images.append(adv_image[None].transpose(0, 3, 1, 2))

        tmp_image = tmp_image.resize((res, res), resample=Image.LANCZOS)
        tmp_image = np.array(tmp_image).astype(np.float32) / 255.0
        tmp_image = tmp_image[None].transpose(0, 3, 1, 2)
        images.append(tmp_image)

        clean_all_acc += clean_acc
        adv_all_acc += adv_acc

    print("Clean acc: {}%".format(clean_all_acc / len(all_images) * 100))
    print("Adv acc: {}%".format(adv_all_acc / len(all_images) * 100))

    images = np.concatenate(images)
    adv_images = np.concatenate(adv_images)

    """
            Test the robustness of the generated adversarial examples across a variety of normally trained models or
            adversarially trained models.
    """
    model_transfer(images, adv_images, label, res, save_path=save_dir, args=args)

