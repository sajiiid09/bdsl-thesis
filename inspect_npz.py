import glob, numpy as np, os
NPZ_DIR = r'C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/multimodal_6signers'
files = glob.glob(os.path.join(NPZ_DIR,'*.npz'))
print('Found', len(files), 'npz files')
for f in files[:5]:
    print('\nFile:', os.path.basename(f))
    try:
        d=np.load(f)
        print('Keys:', list(d.keys()))
        for k in d.keys():
            print(' ',k, d[k].shape)
    except Exception as e:
        print(' ERROR reading', e)
