"""Optional OIDC identity for durable, account-scoped history.

Configure Streamlit's [auth] section via .streamlit/secrets.toml. This module never
falls back to an email address as a security principal; the OIDC subject is used.
"""
from __future__ import annotations
import os
import streamlit as st

def identity():
    try:
        user = st.user
        if bool(getattr(user, "is_logged_in", False)):
            subject = str(getattr(user, "sub", "") or "").strip()
            if subject:
                return {
                    "owner_id": "oidc:" + subject,
                    "email": str(getattr(user, "email", "") or "")[:320],
                    "name": str(getattr(user, "name", "") or "")[:200],
                    "authenticated": True,
                }
    except Exception:
        pass
    return {"owner_id": "", "email": "", "name": "", "authenticated": False}

def render_auth_gate():
    ident = identity()
    required = os.getenv("BIOVISION_REQUIRE_AUTH", "false").lower() in {"1","true","yes","on"}
    if ident["authenticated"]:
        with st.sidebar:
            st.caption("Signed in" + (": " + ident["email"] if ident["email"] else ""))
            if st.button("Sign out", key="biovision_signout"):
                st.logout()
                st.rerun()
        return ident
    if required:
        st.title("BioVision AI · Sign in required")
        st.write("Sign in with the configured identity provider to access private analysis history.")
        try:
            if st.button("Continue with Google", type="primary", key="biovision_login"):
                st.login()
        except Exception:
            st.error("Google sign-in is not configured. Add the OIDC client ID, client secret, redirect URI and cookie secret in Render environment variables.")
        st.stop()
    return ident
