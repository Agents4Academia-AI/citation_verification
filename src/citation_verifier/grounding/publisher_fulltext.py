"""Optional publisher full text, adapted from Klara Kaleb's PRIOR adapters.

Credentials stay in the environment. Missing keys, access errors, and metadata-only
responses fail closed. Returned provenance never contains credentials.
"""
from __future__ import annotations

import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

_MAX_BYTES = 25_000_000


def _get(url: str, headers: dict[str, str], timeout: int) -> bytes:
    # Do not forward publisher credentials to redirect destinations.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
            data = response.read(_MAX_BYTES + 1)
            return data if len(data) <= _MAX_BYTES else b""
    except Exception:
        return b""


def _xml_body(data: bytes, doi: str) -> str:
    """Require a structured article body and the requested DOI, not a long abstract."""
    from .oa_fulltext import _html_to_text

    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""
    if doi.lower() not in " ".join(root.itertext()).lower():
        return ""
    bodies = [node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "body"]
    if not bodies:
        return ""
    body = max((_html_to_text(ET.tostring(n, encoding="unicode")) for n in bodies), key=len)
    if len(body) < 1000:
        return ""
    titles = [" ".join(n.itertext()) for n in root.iter()
              if n.tag.rsplit("}", 1)[-1] in {"article-title", "title"}]
    return "\n".join(titles[:5]) + "\n" + body


def publisher_fulltext(doi: str, *, title: str | None = None, timeout: int = 20,
                       max_chars: int = 200_000):
    """Try only the DOI's applicable publisher API, using caller-supplied credentials."""
    from .fulltext import FullTextResult, _pdf_text, _text_matches_paper
    from .oa_fulltext import _norm_doi

    doi = _norm_doi(doi)
    lower = doi.lower()
    headers = {"User-Agent": "citation-verifier/0.1", "Accept": "application/xml"}
    encoded = urllib.parse.quote(doi, safe="/")
    if lower.startswith(("10.1016/", "10.1006/")):
        channel, env = "elsevier_api", "ELSEVIER_API_KEY"
        url = f"https://api.elsevier.com/content/article/doi/{encoded}"
        headers["X-ELS-APIKey"] = os.environ.get(env, "")
        if token := os.environ.get("ELSEVIER_INSTTOKEN"):
            headers["X-ELS-Insttoken"] = token
    elif lower.startswith(("10.1007/", "10.1038/", "10.1186/")):
        channel, env = "springer_oa_api", "SPRINGER_API_KEY"
        url = f"https://api.springernature.com/openaccess/jats/doi/{encoded}"
    elif lower.startswith(("10.1002/", "10.1111/")):
        channel, env = "wiley_tdm_api", "WILEY_API_KEY"
        url = f"https://api.wiley.com/onlinelibrary/tdm/v1/articles/{encoded}"
        headers.update({"Wiley-TDM-Client-Token": os.environ.get(env, ""),
                        "Accept": "application/pdf"})
    else:
        return FullTextResult("")
    if not (key := os.environ.get(env)):
        return FullTextResult("", tried=(f"{channel}: credential not configured",))
    request_url = url
    if channel == "springer_oa_api":
        request_url += "?" + urllib.parse.urlencode({"api_key": key})
    data = _get(request_url, headers, timeout)
    if channel == "wiley_tdm_api":
        text = _pdf_text(data, title or "")[0] if data.startswith(b"%PDF-") else ""
    else:
        text = _xml_body(data, doi) if data else ""
    if text and (not title or _text_matches_paper(text, title)):
        return FullTextResult(text[:max_chars], channel, url)
    return FullTextResult("", tried=(f"{channel}: no matching article body returned",))
