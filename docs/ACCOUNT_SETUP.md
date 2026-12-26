# Account login and durable history setup

BioVision uses Streamlit OpenID Connect (OIDC) with Google as the example identity provider. The app uses the provider's stable `sub` claim as the PostgreSQL owner key; email is profile metadata only. Analysis history queries are filtered by that owner key.

## Render environment variables

Create an OAuth 2.0 Web application client in Google Cloud Console. Add the exact redirect URI:

`https://biovision-ai-2.onrender.com/oauth2callback`

Set these Render environment variables (never commit values or paste secrets into chat):

- `OIDC_CLIENT_ID`: OAuth web client ID
- `OIDC_CLIENT_SECRET`: OAuth web client secret
- `OIDC_COOKIE_SECRET`: a cryptographically random secret of at least 32 bytes
- `OIDC_REDIRECT_URI`: `https://biovision-ai-2.onrender.com/oauth2callback`
- `BIOVISION_REQUIRE_AUTH`: `true`

The Render startup script creates the Streamlit secrets file at runtime. Do not add the generated file to Git. Redeploy after setting the variables. For local development, use `.streamlit/secrets.toml` and keep it out of version control.

## Data isolation

- Authenticated owner keys are derived from OIDC `sub`, not user-editable email.
- PostgreSQL analysis rows are queried by owner key.
- The `app_users` table stores minimal profile metadata.
- Existing session-scoped demo records are not automatically migrated to accounts.
- This is application-level isolation, not a formal security certification. Complete an independent security review before storing sensitive patient data.

## Demo mode

If credentials are not configured and `BIOVISION_REQUIRE_AUTH=false`, the app stays available in demo mode. History is session-scoped and is not a durable account. Do not use demo mode for private or sensitive records.
