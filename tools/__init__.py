from .web_tools import web_search, fetch_webpage
from .pdf_tools import read_pdf, read_docx, read_excel, read_image
from .code_tools import run_python
from .audio_tools import transcribe_audio
from .data_loader import iter_level

TOOLS = [
    web_search,
    fetch_webpage,
    read_pdf,
    read_docx,
    read_excel,
    read_image,
    run_python,
    transcribe_audio,
]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}