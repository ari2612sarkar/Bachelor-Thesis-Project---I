"""FastAPI application: read-only HTML pages + a thin JSON API.

Both the HTML routes and the JSON API routes call straight into `pages`/
`data_access` -- there is exactly one place business logic lives, and it is
not this file. A route here does three things at most: parse query params,
call one context builder, render or return it.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import data_access as da
from . import pages
from . import render

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent

app = FastAPI(
    title="Indian Traditional Art -- Annotation Dashboard",
    description="Read-only viewer over the annotation engine's resolved output.",
)

templates = Jinja2Templates(directory=str(DASHBOARD_DIR / "templates"))
templates.env.filters["humanize"] = render.humanize
templates.env.filters["fmt"] = render.format_value
templates.env.filters["status_label"] = render.status_label
templates.env.filters["status_css"] = render.status_css

app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR / "static")), name="static")

# `identity.local_path` is always project-root-relative and always starts
# with one of these two prefixes (see engine/ingestion/metadata_source.py's
# IMAGE_SEARCH_ROOTS): "dataset/..." for folk images, "Mughal/dataset/..."
# for Mughal ones. Mounting exactly these two directories at matching URL
# prefixes means `/media/{local_path}` always resolves correctly -- and,
# just as importantly, nothing else under the project root (source code,
# credentials, metadata CSVs) is ever served.
app.mount(
    "/media/dataset", StaticFiles(directory=str(PROJECT_ROOT / "dataset")),
    name="media-dataset",
)
if (PROJECT_ROOT / "Mughal" / "dataset").exists():
    app.mount(
        "/media/Mughal/dataset",
        StaticFiles(directory=str(PROJECT_ROOT / "Mughal" / "dataset")),
        name="media-mughal",
    )


def _not_found(request: Request, message: str):
    return templates.TemplateResponse(
        request, "not_found.html", {"message": message}, status_code=404,
    )


# ---------------------------------------------------------------------------
#  HTML pages
# ---------------------------------------------------------------------------
@app.get("/")
def home():
    return RedirectResponse(url="/images")


@app.get("/image/{image_id}")
def image_detail(request: Request, image_id: str):
    if not da.image_exists(image_id):
        return _not_found(request, f"No image named '{image_id}'.")
    ctx = pages.image_detail_context(image_id)
    return templates.TemplateResponse(request, "image_detail.html", ctx)


@app.get("/image/{image_id}/provenance/{field}")
def provenance(request: Request, image_id: str, field: str):
    if not da.image_exists(image_id):
        return _not_found(request, f"No image named '{image_id}'.")
    try:
        ctx = pages.provenance_context(image_id, field)
    except da.NotFoundError:
        return _not_found(request, f"'{field}' has no resolved claims on {image_id}.")
    return templates.TemplateResponse(request, "provenance.html", ctx)


@app.get("/images")
def image_explorer(
    request: Request,
    q: str | None = Query(default=None),
    tradition: str | None = Query(default=None),
    artist: str | None = Query(default=None),
    status: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
):
    ctx = pages.image_explorer_context(
        search=q, tradition=tradition, artist=artist, status=status, page=page,
    )
    return templates.TemplateResponse(request, "image_explorer.html", ctx)


@app.get("/stats")
def stats_page(request: Request):
    ctx = pages.stats_context()
    return templates.TemplateResponse(request, "stats.html", ctx)


@app.get("/review")
def review_page(
    request: Request,
    status: str | None = Query(default=None),
    field: str | None = Query(default=None),
    tradition: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
):
    ctx = pages.review_context(status=status, field=field, tradition=tradition, page=page)
    return templates.TemplateResponse(request, "review.html", ctx)


# ---------------------------------------------------------------------------
#  JSON API -- the clean data-access boundary, directly testable and usable
#  by anything other than this server's own templates.
# ---------------------------------------------------------------------------
@app.get("/api/image/{image_id}")
def api_image(image_id: str):
    if not da.image_exists(image_id):
        raise HTTPException(404, f"No image named '{image_id}'.")
    return JSONResponse(da.get_image_record(image_id))


@app.get("/api/images")
def api_images(
    q: str | None = None, tradition: str | None = None, artist: str | None = None,
    status: str | None = None, limit: int = 60, offset: int = 0,
):
    images, total = da.list_images(
        search=q, tradition=tradition, artist=artist, status=status,
        limit=limit, offset=offset,
    )
    return {"images": images, "total": total, "limit": limit, "offset": offset}


@app.get("/api/stats")
def api_stats():
    return JSONResponse(da.get_statistics())


@app.get("/api/review")
def api_review(
    status: str | None = None, field: str | None = None, tradition: str | None = None,
    limit: int = 100, offset: int = 0,
):
    rows, total = da.review_queue_rows(
        status=status, field=field, tradition=tradition, limit=limit, offset=offset,
    )
    return {"rows": rows, "total": total, "limit": limit, "offset": offset}
