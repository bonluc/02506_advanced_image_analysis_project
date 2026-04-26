import torch

# function that flips an image horizontally and vertically, and rotates it by 90 degrees
def augment_image(image, mask):
    # Flip horizontally
    image = torch.flip(image, dims=[2])
    mask = torch.flip(mask, dims=[2])
    # Flip vertically
    image = torch.flip(image, dims=[1])
    mask = torch.flip(mask, dims=[1])
    # Rotate by 90 degrees
    image = torch.rot90(image, k=1, dims=[1, 2])
    mask = torch.rot90(mask, k=1, dims=[1, 2])
    return image, mask