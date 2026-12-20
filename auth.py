import hashlib
import hmac
import json
import os
import secrets
import tempfile
from dotenv import load_dotenv

load_dotenv()

VALID_ROLES = ('Operator', 'Maintenance Engineer', 'Plant Manager', 'CFO', 'Admin')
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _DKLEN = 16384, 8, 1, 32
_PBKDF2_ITERS = 310000
_MIN_PASSWORD_LEN = 8

_ENV_ACCOUNTS = (
    ('ASSETIQ_ADMIN_USER', 'ASSETIQ_ADMIN_PASSWORD', 'Admin', None),
    ('ASSETIQ_MANAGER_USER', 'ASSETIQ_MANAGER_PASSWORD', 'Plant Manager', None),
    ('ASSETIQ_CFO_USER', 'ASSETIQ_CFO_PASSWORD', 'CFO', None),
    ('ASSETIQ_ENGINEER_USER', 'ASSETIQ_ENGINEER_PASSWORD', 'Maintenance Engineer', 'ASSETIQ_ENGINEER_ID'),
    ('ASSETIQ_OPERATOR_USER', 'ASSETIQ_OPERATOR_PASSWORD', 'Operator', 'ASSETIQ_OPERATOR_ID'),
)


def _users_path():
    base = os.path.dirname(os.path.abspath(__file__))
    return os.getenv('ASSETIQ_USERS_FILE', os.path.join(base, 'data', 'users.json'))


def _get_setting(key):
    val = os.getenv(key)
    if val:
        return val.strip()
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ''


def hash_password(password):
    salt = secrets.token_bytes(16)
    if hasattr(hashlib, 'scrypt'):
        dk = hashlib.scrypt(
            password.encode('utf-8'),
            salt=salt,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            dklen=_DKLEN,
        )
        return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"
    dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, _PBKDF2_ITERS, dklen=_DKLEN)
    return f"pbkdf2_sha256${_PBKDF2_ITERS}${salt.hex()}${dk.hex()}"


def verify_password(password, encoded):
    try:
        parts = encoded.split('$')
        if parts[0] == 'scrypt' and len(parts) == 6 and hasattr(hashlib, 'scrypt'):
            _, n, r, p, salt_hex, hash_hex = parts
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(hash_hex)
            dk = hashlib.scrypt(
                password.encode('utf-8'),
                salt=salt,
                n=int(n),
                r=int(r),
                p=int(p),
                dklen=len(expected),
            )
            return hmac.compare_digest(dk, expected)
        if parts[0] == 'pbkdf2_sha256' and len(parts) == 4:
            _, iters, salt_hex, hash_hex = parts
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(hash_hex)
            dk = hashlib.pbkdf2_hmac(
                'sha256',
                password.encode('utf-8'),
                salt,
                int(iters),
                dklen=len(expected),
            )
            return hmac.compare_digest(dk, expected)
    except Exception:
        return False
    return False


def _save_users(users):
    path = _users_path()
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=folder, prefix='.users_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(users, f, indent=2)
        os.replace(tmp_path, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _load_users():
    path = _users_path()
    users = {}
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict):
                users = data
        except Exception:
            users = {}
    changed = False
    for user_env, pass_env, role, scope_env in _ENV_ACCOUNTS:
        uname = _get_setting(user_env).lower()
        pwd = _get_setting(pass_env)
        if uname and pwd and uname not in users:
            users[uname] = {
                'password_hash': hash_password(pwd),
                'role': role,
                'scope_id': _get_setting(scope_env) if scope_env else None,
            }
            changed = True
    if changed:
        _save_users(users)
    return users


def configured_users_count():
    return len(_load_users())


def authenticate(username, password):
    uname = (username or '').strip().lower()
    if not uname or not password:
        return None
    users = _load_users()
    rec = users.get(uname)
    if not rec:
        # Run a dummy verification to keep timing uniform
        verify_password(password, _DUMMY_HASH)
        return None
    if rec.get('role') not in VALID_ROLES:
        return None
    if not verify_password(password, rec.get('password_hash', '')):
        return None
    return {
        'username': uname,
        'role': rec['role'],
        'scope_id': rec.get('scope_id') or None,
    }


def change_password(username, current_password, new_password, confirm_password):
    uname = (username or '').strip().lower()
    if not uname:
        return False, 'Not signed in.'
    if not current_password or not new_password or not confirm_password:
        return False, 'Please fill in all password fields.'
    if new_password != confirm_password:
        return False, 'New password and confirmation do not match.'
    if len(new_password) < _MIN_PASSWORD_LEN:
        return False, f'New password must be at least {_MIN_PASSWORD_LEN} characters.'
    if new_password == current_password:
        return False, 'New password must be different from your current password.'
    users = _load_users()
    rec = users.get(uname)
    if not rec or not verify_password(current_password, rec.get('password_hash', '')):
        return False, 'Current password is incorrect.'
    rec['password_hash'] = hash_password(new_password)
    users[uname] = rec
    _save_users(users)
    return True, 'Password updated successfully.'


_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
