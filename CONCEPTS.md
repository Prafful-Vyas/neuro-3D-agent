# Concepts Glossary

⬅️ Back to **[README.md](README.md)** for setup, running instructions, and architecture overview.

This document explains the domain (medical imaging) and engineering (software/AI) concepts used
throughout Neuro3D-Agent, along with the terminology you'll encounter while reading the code.

The project has two halves that meet in the middle:

1. A **medical imaging pipeline** ([models/inference_3d.py](models/inference_3d.py)) that loads a
   3D brain scan and computes measurements from it.
2. An **LLM agent** ([backend/agent_utils.py](backend/agent_utils.py)) that decides *when* to run
   that pipeline based on a natural-language question, and turns the numeric results into a
   readable report.

---

## Part 1 — Medical Imaging Domain Concepts

### NIfTI (`.nii`, `.nii.gz`)

**N**euroimaging **I**nformatics **T**echnology **I**nitiative format — the standard file format
for storing 3D (and 4D) brain scan data. A `.nii.gz` file is a gzip-compressed NIfTI file. It
contains two things:

- A **header**: metadata like image dimensions, voxel spacing, and spatial orientation.
- The **image data**: a 3D (sometimes 4D, for time series) grid of intensity values.

In this project, `download_data.py` fetches a sample NIfTI brain volume, and
[inference_3d.py](models/inference_3d.py) loads it with `nibabel.load()`.

### Voxel

The 3D equivalent of a pixel — "**vo**lume element." Where a 2D image is a grid of pixels, a 3D
scan is a grid of voxels, each holding one intensity value (how bright/dark that point in the
brain is on the scan). A brain MRI might be a `256 x 256 x 256` grid — over 16 million voxels.

### Voxel spacing / resolution (`voxel_dims`)

Each voxel represents a physical volume, typically measured in millimeters (e.g. `1.0mm x 1.0mm x
1.0mm`). This comes from the NIfTI header via `header.get_zooms()`. It's essential for converting
"number of voxels" into a real-world physical volume — you can't compute a volume in cubic
centimeters without knowing how big each voxel actually is in the real world.

```python
voxel_dims = header.get_zooms()[:3]          # e.g. (1.0, 1.0, 1.0) mm
voxel_volume_mm3 = np.prod(voxel_dims)        # volume of a single voxel
```

### Volumetric analysis / volume in cc

"cc" = cubic centimeters (equivalent to milliliters). Once you know how many voxels were flagged
as abnormal and how big each voxel is, you can compute a physical volume:

```
total_volume_cc = (segmented_voxels * voxel_volume_mm3) / 1000.0
```

(Dividing by 1000 converts mm³ → cm³, since 1 cm³ = 1000 mm³.) This is the kind of measurement a
radiologist uses to track tumor size over time — e.g., "the lesion is 22.4 cc, up from 18.0 cc at
the last scan."

### Spatial orientation / RAS

Medical scanners can store 3D data with different axis conventions (which direction is "up",
"forward", etc.). **RAS** (**R**ight-**A**nterior-**S**uperior) is a standard convention where the
three axes point toward the patient's right, the front (anterior) of the body, and the top
(superior) of the head. Standardizing every scan to RAS before processing ensures that "left" and
"right" in the data always mean the same thing, regardless of how the original scanner saved the
file. This is done via MONAI's `Orientationd(axcodes="RAS")` transform.

### Segmentation (semantic segmentation)

The task of labeling *every voxel* in a scan as belonging to some category (e.g., "tumor" vs.
"healthy tissue" vs. "background"). This is different from classification (labeling the whole
image) — segmentation produces a mask, a same-shaped array of 0s and 1s (or class IDs) that
outlines *exactly which voxels* belong to the region of interest.

### Intensity thresholding

A simple way to approximate segmentation: pick a brightness cutoff and flag every voxel above it.
In [inference_3d.py](models/inference_3d.py), the pipeline computes the 98.5th percentile of voxel
intensities and marks anything brighter than that as part of the "anomaly" mask:

```python
threshold = np.percentile(raw_voxels, 98.5)
segmented_mask = (raw_voxels > threshold).astype(np.uint8)
```

This is a placeholder standing in for a real trained segmentation model (see **Swin UNETR**
below) — it's deterministic, fast, and doesn't require downloading multi-gigabyte model weights,
but it isn't clinically meaningful. The code comments call this out explicitly as an MVP
shortcut.

### Hyperintensity

A region in an MRI that appears brighter than surrounding tissue. Hyperintense regions often
correspond to abnormalities (edema, tumors, lesions) depending on the MRI sequence used, which is
why "highest-intensity voxels" are used here as a stand-in for anomaly detection.

### Swin UNETR (mentioned in README, not actually run in code)

A real deep learning architecture for 3D medical image segmentation, combining:

- **UNETR** ("UNEt TRansformers"): a U-Net-shaped network (encoder that downsamples, decoder that
  upsamples, with skip connections between matching resolutions) where the encoder is a
  Transformer instead of plain convolutions.
- **Swin Transformer**: a Vision Transformer variant that processes the image in local windows
  and merges them hierarchically, making it efficient enough to run on large 3D volumes.

The README describes this as the intended production model; the current code uses the simpler
percentile-thresholding approach described above instead.

### PHI / HIPAA

**PHI** = Protected Health Information (patient data covered by privacy law). **HIPAA** = Health
Insurance Portability and Accountability Act, the US law governing how health data must be
protected. The project's "run everything locally, no external API calls" design (local LLM via
Ollama, local inference, no cloud calls) is meant to help keep PHI from ever leaving the machine
it's processed on — a common requirement for healthcare software.

---

## Part 2 — Deep Learning / Imaging Pipeline Engineering Concepts

### MONAI

**M**edical **O**pen **N**etwork for **AI** — an open-source PyTorch-based framework purpose-built
for medical imaging (as opposed to general computer vision libraries). It provides:

- Loaders for medical formats like NIfTI/DICOM (`LoadImaged`)
- Spatial transforms aware of medical orientation conventions (`Orientationd`)
- Utilities for working with 3D data specifically (most general deep learning tooling assumes 2D
  images)

### `Compose` and the `...d` (dictionary-based) transforms

MONAI transforms are chained together with `Compose([...])`, similar to a pipeline. Each step
receives a dict and returns a dict — this project's `data_dict = {"image": file_path}` gets
passed through `LoadImaged` → `EnsureChannelFirstd` → `Orientationd` → `ScaleIntensityd`, with
each transform reading/modifying the `"image"` key. The trailing `d` on each transform name is a
MONAI convention meaning "**d**ictionary-based" — these operate on a dict of named tensors instead
of a raw tensor, which matters when you have multiple related arrays (e.g., an image and its
segmentation label) that need to move through the pipeline together.

- `LoadImaged`: reads the file off disk into an array.
- `EnsureChannelFirstd`: rearranges the array so the channel dimension comes first (`[C, D, H,
  W]`), the layout PyTorch models expect.
- `Orientationd`: reorders/flips axes to match a target convention (RAS — see above).
- `ScaleIntensityd`: normalizes voxel intensity values (e.g., rescales to a `[0, 1]` range),
  since raw scanner intensities can vary widely between machines/protocols.

### Tensor

A multi-dimensional array — PyTorch's core data structure (similar to a NumPy array, but with
GPU support and automatic differentiation built in). Here, `processed_tensor` holds the
preprocessed 3D volume in the shape the model pipeline expects.

### Channel dimension

Beyond the spatial dimensions (depth, height, width), deep learning tensors have a "channel"
dimension for parallel data streams — in a color photo, red/green/blue are 3 channels; in medical
imaging, a single grayscale scan is 1 channel. `EnsureChannelFirstd` guarantees this dimension
exists and comes first, and later the code does `.numpy()[0]` to drop it again once it's no
longer needed for array math.

### NumPy percentile thresholding

`np.percentile(raw_voxels, 98.5)` finds the intensity value below which 98.5% of all voxels fall
— i.e., "the brightness cutoff for the top 1.5% brightest voxels in the scan." This is a
statistical way to isolate the most extreme values without hardcoding a fixed brightness number,
so it adapts automatically to each scan's own intensity range.

---

## Part 3 — Agentic AI / LLM Engineering Concepts

### LLM (Large Language Model)

A neural network trained to predict and generate text. Here, **Llama 3** (an open-weight model
from Meta) is the LLM doing the reasoning and report-writing.

### Ollama

A tool for running open-weight LLMs (like Llama 3) locally on your own machine, exposing them
through a simple local API. `OllamaLLM(model="llama3", ...)` in
[agent_utils.py](backend/agent_utils.py) connects to a Llama 3 model running via Ollama on
`localhost`, rather than calling out to a cloud LLM API — this is what keeps patient data from
leaving the machine (see PHI/HIPAA above).

### Agent (in the LangChain sense)

Normally, an LLM just turns text into text. An **agent** is an LLM wrapped in a loop that lets it
*take actions* — calling external functions ("tools"), observing the results, and deciding what
to do next — rather than answering purely from what it already knows. In this project, the LLM
itself doesn't know how to segment an MRI or compute a tumor volume; it decides *when* to call the
`segment_3d_volume` tool (which runs real code) and then writes up the numeric results it gets
back in plain English.

### Tool / tool-calling

A **tool** is a regular function exposed to the LLM with a name, description, and expected inputs
so the model can choose to invoke it. In [agent_utils.py](backend/agent_utils.py):

```python
@tool
def segment_3d_volume(file_path: str) -> dict:
    """Useful when you need to analyze a 3D medical scan file..."""
    return run_3d_segmentation(file_path)
```

The `@tool` decorator (from LangChain) turns this plain Python function into something the LLM
can "see" and call. The docstring is not just documentation — it's what the LLM reads to decide
*whether* this tool is relevant to a given question, so its wording matters as much as the code.

### Tool-calling loop / ReAct pattern

**ReAct** = "**Rea**son + **Act**." Instead of answering in one shot, the LLM is prompted to
alternate between:

1. **Thought** — reasoning about what to do next, in plain text.
2. **Action** — a structured call to a tool (here, formatted as a JSON block).
3. **Observation** — the real result returned by that tool (fed back into the conversation).
4. Repeat until it has enough information, then produce a **Final Answer**.

The long `system_message` string in `initialize_agent()` is literally teaching the local Llama 3
model this exact protocol — telling it what format to output `Thought`/`Action`/`Final Answer` in,
because (unlike some larger hosted models) small local models need very explicit, example-driven
instructions to reliably produce parseable structured output.

### `create_structured_chat_agent` / `AgentExecutor`

Two LangChain building blocks:

- `create_structured_chat_agent(llm, tools, prompt)`: wires the LLM, the available tools, and the
  prompt template together into an "agent" — something that can decide the next action given the
  conversation so far.
- `AgentExecutor(agent=..., tools=..., verbose=True, handle_parsing_errors=True)`: actually
  *runs* the ReAct loop — repeatedly asking the agent for its next thought/action, executing tool
  calls, feeding results back in, until it gets a Final Answer. `verbose=True` prints each step to
  the console (useful for watching the agent's reasoning while debugging).
  `handle_parsing_errors=True` tells it to recover gracefully if the LLM's output doesn't match
  the expected JSON format, instead of crashing.

### `agent_scratchpad`

The running transcript of the agent's own thoughts, actions, and tool observations *within the
current query*, re-inserted into the prompt on every loop iteration so the model can see what it
already tried. It's the mechanism that gives the ReAct loop memory across its own intermediate
steps.

### Prompt template

`ChatPromptTemplate.from_messages([...])` defines the fixed structure of what gets sent to the
LLM on every call — a system message (instructions/role) plus a slot for the human's actual
question and the scratchpad. Templating separates the *fixed instructions* (how to behave) from
the *variable content* (this specific user's question).

### Temperature

`OllamaLLM(model="llama3", temperature=0)` — controls how random/creative the model's output is.
`0` means "as deterministic as possible" (always prefer the most likely next word). This matters
for an agent that needs to reliably produce exact-format JSON tool calls and consistent clinical
report language — you don't want creative variation in a diagnostic summary.

### Structured output

The requirement that the LLM's response follow an exact, machine-parseable format (here, a
specific JSON shape for `action`/`action_input`) rather than free-form prose, so that the
surrounding Python code can reliably extract "which tool to call, with what arguments."

---

## Part 4 — Backend/Web Engineering Concepts

### FastAPI

A Python web framework for building APIs, used here to expose a single `/analyze` HTTP endpoint
([backend/main.py](backend/main.py)) that the frontend calls. It's built on Python's `async`/
`await` and automatically validates request data against type hints (e.g., `Pydantic` models).

### `async def` / `await` (asynchronous I/O)

`async def analyze_scan(...)` defines a coroutine — a function that can pause while waiting on
slow I/O (like reading an uploaded file) without blocking the entire server from handling other
requests in the meantime. `await file.read()` reads the uploaded file's bytes asynchronously.

### Uvicorn

The **ASGI** (Asynchronous Server Gateway Interface) server that actually runs a FastAPI app —
FastAPI defines *what* to do with a request; Uvicorn is the process that listens on a network
port and dispatches incoming HTTP requests into the app. `uvicorn.run(app, host=..., port=...)`
starts it.

### Multipart form upload

HTTP has a special encoding (`multipart/form-data`) for requests that mix regular text fields and
binary file data in one submission — this is what lets a single POST to `/analyze` carry both the
free-text `query` and the uploaded scan `file` together. FastAPI's `Form(...)` and `File(...)`
parameter markers tell it to expect and parse this format.

### Pydantic `BaseModel`

A data-validation library FastAPI uses internally to define and enforce the shape of request/
response data. (Imported in `main.py`, though this project's single endpoint uses simple `Form`/
`File` parameters directly rather than a full `BaseModel` schema.)

### Streamlit

A Python framework for building simple interactive web UIs directly from a script — no separate
HTML/JS/CSS required. [frontend/app.py](frontend/app.py) uses it to render the file uploader, the
chat text box, and the "Run Agent Diagnostics" button, and reruns the whole script top-to-bottom
each time the user interacts with a widget (Streamlit's core execution model).

### `st.spinner`, `st.session` widgets

Streamlit-specific UI helpers: `st.spinner(...)` shows a loading indicator while a blocking call
(the `requests.post` to the backend) is in flight; `st.file_uploader`, `st.text_area`, and
`st.button` are the input widgets that make up the page.

### Client-server split (why two processes)

This project deliberately runs two separate servers: FastAPI (port `8000`) owns the model/agent
logic, and Streamlit (port `8501`) owns the UI and talks to FastAPI over plain HTTP
(`requests.post`) like any other client. This separation means the heavy ML/agent code isn't
coupled to the UI framework, and the same backend API could serve a different frontend later.

### `uv`

A fast Python package/environment manager (used here in place of `pip`/`venv` directly) —
`uv venv` creates the virtual environment at `.venv/`, and `uv pip install ...` installs
dependencies into it. `pyproject.toml` declares the project metadata.

---

## Part 5 — How the pieces fit together (end-to-end flow)

```
1. User uploads a .nii.gz scan + types a question in Streamlit (frontend/app.py)
2. Streamlit POSTs {query, file} to FastAPI's /analyze endpoint (backend/main.py)
3. FastAPI saves the file to uploaded_scans/, appends the file path to the query text,
   and hands it to the LangChain AgentExecutor (backend/agent_utils.py)
4. The local Llama 3 model (via Ollama) reasons about the query (ReAct loop) and decides
   to call the segment_3d_volume tool with the file path
5. That tool calls run_3d_segmentation() (models/inference_3d.py), which:
     - loads the NIfTI file with nibabel
     - reads voxel spacing from the header
     - runs it through a MONAI preprocessing pipeline (load → channel-first → RAS → scale)
     - thresholds the top 1.5% brightest voxels as an "anomaly" mask
     - computes segmented voxel count and volume in cc
6. The raw metrics (a dict) are returned to the agent as a tool "Observation"
7. Llama 3 turns those numbers into a natural-language "Final Answer" diagnostic summary
8. FastAPI returns {response: <summary>} as JSON; Streamlit displays it in the chat UI
```
