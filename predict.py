"""Predict a binary foreground mask from a saved U-Net checkpoint."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model import UNet


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('prediction.png'))
    args=p.parse_args()
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=UNet(checkpoint['base'],checkpoint['depth'],checkpoint.get('normalization',False))
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    image=Image.open(args.image).convert('RGB'); original_size=image.size
    size=checkpoint['size']
    x=np.asarray(image.resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255
    x=torch.from_numpy(x.transpose(2,0,1)).unsqueeze(0)
    with torch.no_grad():
        pred=(model(x).sigmoid()[0,0]>=checkpoint['threshold']).numpy().astype('uint8')*255
    args.output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pred).resize(original_size,Image.Resampling.NEAREST).save(args.output)
    print(f'Saved mask to {args.output}')

if __name__=='__main__': main()
