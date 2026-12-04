"""Cross-platform download and safe extraction of the official Drive mirror."""
import argparse
from pathlib import Path
import zipfile


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,help='Use an already downloaded archive')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent/'raw'
    root.mkdir(exist_ok=True)
    archive=args.archive or root/'msps.zip'
    if not archive.exists():
        if args.archive:
            raise SystemExit(f'Archive not found: {archive}')
        import gdown
        url='https://drive.google.com/uc?id=1X3F0fwZMI4bk8dXYewu9eBVJDeEz6eoY'
        if not gdown.download(url,str(archive),quiet=False):
            raise SystemExit('Download failed. See data/README.md for manual download.')
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (root/item.filename).resolve().is_relative_to(root.resolve()):
                raise ValueError('Unsafe archive path')
        z.extractall(root)
    expected=root/'MSPS'
    for split in ['train','test']:
        if not (expected/split/'images').is_dir() or not (expected/split/'labels01').is_dir():
            raise SystemExit('Unexpected folder layout; see data/README.md and set MSPS_DATA_DIR.')
        print(split,len(list((expected/split/'images').glob('*.png'))))


if __name__=='__main__':main()
