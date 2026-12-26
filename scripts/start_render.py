"""Create Streamlit OIDC secrets from Render environment variables, then start app."""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path

root=Path(__file__).resolve().parents[1]
client=os.getenv("OIDC_CLIENT_ID","").strip()
secret=os.getenv("OIDC_CLIENT_SECRET","").strip()
cookie=os.getenv("OIDC_COOKIE_SECRET","").strip()
redirect=os.getenv("OIDC_REDIRECT_URI","").strip()
if all((client,secret,cookie,redirect)):
    def q(value):
        return '"' + value.replace("\\","\\\\").replace('"','\\"').replace("\n","") + '"'
    folder=root/".streamlit"
    folder.mkdir(exist_ok=True)
    content="[auth]\n"+f"redirect_uri = {q(redirect)}\n"+"cookie_secret = "+q(cookie)+"\n"+"client_id = "+q(client)+"\n"+"client_secret = "+q(secret)+"\n"+"server_metadata_url = "+q("https://accounts.google.com/.well-known/openid-configuration")+"\n"
    (folder/"secrets.toml").write_text(content,encoding="utf-8")
elif os.getenv("BIOVISION_REQUIRE_AUTH","false").lower() in {"1","true","yes","on"}:
    raise SystemExit("BIOVISION_REQUIRE_AUTH is enabled but OIDC_CLIENT_ID, OIDC_CLIENT_SECRET, OIDC_COOKIE_SECRET and OIDC_REDIRECT_URI are not all configured.")
port=os.getenv("PORT","10000")
os.chdir(root)
os.execv(sys.executable,[sys.executable,"-m","streamlit","run","app.py","--server.port",port,"--server.address","0.0.0.0"])
