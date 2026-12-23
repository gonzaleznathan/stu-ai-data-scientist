# Public hosting

**Status: the code is on GitHub. The app is not hosted yet.** Hosting waits for the owner's approval.

The public version runs in demo mode, without a language model. It includes the saved real model answers and the evaluation results.

1. In [Streamlit Community Cloud](https://share.streamlit.io), create an app from the repository, with `app.py` as the main file and Python 3.12.
2. No secrets are needed. The app chooses demo mode by itself unless it is started with `--server.address localhost`.
3. Open the link signed out. Check that the sidebar says "Public demo: no AI model", then try a question, an upload and a report download.

Uploads are held in memory for the visit and are not saved by the app. The app asks visitors not to upload private data, because the server belongs
to someone else.
