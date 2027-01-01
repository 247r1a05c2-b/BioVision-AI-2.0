# Persistent model storage setup

The hosted service is connected to the BioVision PostgreSQL database through the Render secret environment variable DATABASE_URL. The application creates the quantum_artifacts table automatically when the Hybrid Quantum ML workspace is opened.

## Enable private, cross-session model storage

Persistent models are scoped to the signed-in Streamlit OIDC subject. Do not replace this with a shared owner ID on a public app.

1. Create a Google OAuth 2.0 Web application credential in Google Cloud Console.
2. Add this exact authorized redirect URI:
   https://biovision-hybrid-quantum.onrender.com/oauth2callback
3. In Render, open the web service and add a Secret File named .streamlit/secrets.toml with the following structure. Use your own values; never commit this file to GitHub.

```toml
[auth]
redirect_uri = "https://biovision-hybrid-quantum.onrender.com/oauth2callback"
cookie_secret = "REPLACE_WITH_A_LONG_RANDOM_SECRET"
client_id = "YOUR_GOOGLE_OAUTH_CLIENT_ID"
client_secret = "YOUR_GOOGLE_OAUTH_CLIENT_SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

4. Redeploy the service.
5. Open Hybrid Quantum ML → Saved models → Sign in to enable persistent model storage.
6. Train a model and choose Save model to my account. The model and optional source dataset bytes are stored under that OIDC subject.

The Google OAuth consent screen may need to be published or your Google account added as a test user. Never share OAuth secrets or patient data in chat.

## Data handling

- Persistent model artifacts are owner-scoped by the OIDC subject.
- Uploaded training files can be included in the artifact only when the save action is used. Store only licensed, de-identified data.
- Do not upload patient identifiers, clinical notes, faces, or protected health information.
- Database availability does not make this project HIPAA-compliant or clinically validated.
