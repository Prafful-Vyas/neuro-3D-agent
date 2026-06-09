import os

from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel

from backend.agent_utils import initialize_agent

app = FastAPI(title="Neuro3D Agent Backend")
agent_executor = initialize_agent()

UPLOAD_DIR = "uploaded_scans"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/analyze")
async def analyze_scan(query: str = Form(...), file: UploadFile = File(None)):
    file_path = ""

    # If a file is uploaded, save it locally to pass to the tool
    if file:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())

    # Append file context to the query so the agent knows where to look
    full_prompt = query
    if file_path:
        full_prompt += (
            f"\n\nThe target file path to analyze is localized at: '{file_path}'"
        )

    # Run the Agent
    response = agent_executor.invoke({"input": full_prompt})

    return {"response": response["output"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
