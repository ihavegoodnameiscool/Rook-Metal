"""Two private generations. A matching digest is required before decoding."""
import os,torch,json,pickle
from recipe import replace_file
from control_data import digest
def save(path,payload):
    tmp=path.with_suffix('.pending')
    side=path.with_suffix('.sha256')
    with tmp.open('wb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    checksum=digest(tmp)
    stamp=path.with_suffix('.pending-sha')
    stamp.write_text(checksum,encoding='ascii')
    # Keep the current generation readable until the backup is complete.
    if path.exists() and side.exists() and digest(path)==side.read_text():
        import shutil
        backup=path.with_suffix('.previous')
        shutil.copyfile(path,backup)
        shutil.copyfile(side,backup.with_suffix('.previous-sha'))
    replace_file(tmp,path)
    replace_file(stamp,side)
def load(path):
    for data,side in [(path,path.with_suffix('.sha256')),(path.with_suffix('.previous'),path.with_suffix('.previous-sha'))]:
        if not (data.is_file() and side.is_file() and digest(data)==side.read_text()):continue
        try:return torch.load(data,map_location='cpu',weights_only=True)
        except (OSError,RuntimeError,EOFError,ValueError,pickle.UnpicklingError):continue
    raise ValueError('No intact private checkpoint')
