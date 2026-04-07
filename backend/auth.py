from fastapi import Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
from .src.config import Config

# X-API-KEY header will be checked for authentication
api_key_header = APIKeyHeader(name="X-API-KEY", auto_error=False)

def get_api_key(api_key_header_auth: str = Security(api_key_header)):
    """Simple API Key validation for backend security."""
    if api_key_header_auth == Config.API_KEY:
        return api_key_header_auth
    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, 
            detail="Invalid or missing API Key"
        )
