import sys
sys.path.insert(0, 'BoxDimensioning')
from src.training.dataset_real import RealLifeBoxDataset

objectron_dir = 'BoxDimensioning/data/objectron'
ds = RealLifeBoxDataset(num_samples=100, objectron_dir=objectron_dir, is_val=False)
print(f'Positive frames: {len(ds.real_frames)}')
print(f'Negative crops: {len(ds.neg_frames)}')
for i in range(6):
    item = ds[i]
    lb = item['is_box'].item()
    shp = item['image'].shape
    print(f'  sample {i}: is_box={lb:.0f}, img={shp}')
print('Dataset OK!')
