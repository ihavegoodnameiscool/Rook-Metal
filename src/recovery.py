"""Two private generations. A matching digest is required before decoding."""
import os,torch,pickle
from recipe import replace_file
from control_data import digest

def matches(data, side):
    # A torn or non-text receipt must not prevent trying the previous generation.
    try:
        return (data.is_file() and side.is_file() and side.stat().st_size == 64
                and side.read_bytes() == digest(data).encode('ascii'))
    except FileNotFoundError:
        return False

def save(path,payload,*,preserve_backup=False):
    tmp=path.with_suffix('.pending')
    side=path.with_suffix('.sha256')
    with tmp.open('wb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    checksum=digest(tmp)
    stamp=path.with_suffix('.pending-sha')
    stamp.write_text(checksum,encoding='ascii')
    # Keep the current generation readable until the backup is complete.
    if not preserve_backup and matches(path,side):
        import shutil
        backup=path.with_suffix('.previous')
        shutil.copyfile(path,backup)
        shutil.copyfile(side,backup.with_suffix('.previous-sha'))
    replace_file(tmp,path)
    replace_file(stamp,side)
def load(path,*,with_origin=False):
    for data,side in [(path,path.with_suffix('.sha256')),(path.with_suffix('.previous'),path.with_suffix('.previous-sha'))]:
        if not matches(data,side):continue
        try:
            value=torch.load(data,map_location='cpu',weights_only=True)
            return (value,data!=path) if with_origin else value
        except (OSError,RuntimeError,EOFError,IndexError,ValueError,pickle.UnpicklingError):continue
    raise ValueError('No intact private checkpoint')
