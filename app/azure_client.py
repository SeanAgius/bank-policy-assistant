"""Send one request to an Azure service and return the JSON reply."""

import json
import urllib.error
import urllib.request


def request(method: str, url: str, key_header: dict, body: dict | None = None) -> dict:
    headers = {"Content-Type": "application/json", "Prefer": "return=representation", **key_header}
    data = None if body is None else json.dumps(body).encode()
    call = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(call, timeout=60) as response:
            text = response.read()
            return json.loads(text) if text else {}
    except urllib.error.HTTPError as error:
        # deleting something that is not there yet is fine
        if method == "DELETE" and error.code == 404:
            return {}
        message = error.read().decode(errors="replace")[:300]
        raise RuntimeError(f"Azure refused the request ({error.code}): {message}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot reach Azure: {error.reason}") from error
