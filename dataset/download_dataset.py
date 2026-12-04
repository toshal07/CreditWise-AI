"""Optional download; authenticate the Kaggle CLI and accept competition terms first."""
import subprocess
import zipfile
from pathlib import Path

def main():
    destination = Path(__file__).resolve().parent / 'raw'
    destination.mkdir(exist_ok=True)
    subprocess.run(['kaggle', 'competitions', 'download', '-c', 'home-credit-default-risk', '-f', 'application_train.csv', '-p', str(destination)], check=True)
    archive = destination/'application_train.csv.zip'
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            with z.open('application_train.csv') as source, (destination/'application_train.csv').open('wb') as target:
                import shutil
                shutil.copyfileobj(source, target)
    print('Downloaded application_train.csv. Run python -m dataset.validate_dataset.')

if __name__ == '__main__':
    main()
