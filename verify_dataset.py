"""Validate the expanded dataset and confirm that held-out image lists are unchanged."""
import argparse
from pathlib import Path
from train import load_data

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data_expanded'))
    p.add_argument('--split',type=Path,default=Path('results_highres/splits.json'))
    args=p.parse_args()
    datasets,splits=load_data(args.data,128,args.split)
    print('Dataset verification passed: valid image/mask pairs, binary masks, no exact duplicates or split overlaps.')
    for key,values in splits.items(): print(f'{key}: {len(values)}')
    print(f'Total: {sum(map(len,datasets))}')
