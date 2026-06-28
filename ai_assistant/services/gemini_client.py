import logging
import os
import socket
import time

import requests
from django.conf import settings

# Le DNS système Windows échoue pour Python alors que le browser utilise DoH.
# On patch getaddrinfo pour résoudre via Google DNS (8.8.8.8) directement.
_orig_getaddrinfo = socket.getaddrinfo

def _google_dns_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    try:
        import dns.resolver
        resolver = dns.resolver.Resolver(configure=False)
        resolver.nameservers = ["8.8.8.8", "8.8.4.4"]
        answers = resolver.resolve(host, "A")
        ip = str(answers[0])
        return _orig_getaddrinfo(ip, port, socket.AF_INET, type, proto, flags)
    except Exception:
        return _orig_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = _google_dns_getaddrinfo

logger = logging.getLogger(__name__)

OPENROUTER_BASE = "https://openrouter.ai/api/v1/chat/completions"

GEMINI_TIMEOUT = getattr(settings, "GEMINI_TIMEOUT", 30)
GEMINI_MAX_RETRIES = getattr(settings, "GEMINI_MAX_RETRIES", 3)
GEMINI_RETRY_DELAY = getattr(settings, "GEMINI_RETRY_DELAY", 1.0)


class GeminiError(RuntimeError):
    pass


class GeminiClient:
    def __init__(self):
        self.api_key = getattr(settings, "GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
        self.model = getattr(settings, "GEMINI_MODEL", os.getenv("GEMINI_MODEL", "google/gemma-3-27b-it"))
        if not self.api_key:
            raise GeminiError("GEMINI_API_KEY is missing.")

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://justicepath.dz",
            "X-Title": "JusticePath AI",
        }

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
            "temperature": 0.7,
        }

        last_error = None
        for attempt in range(1, GEMINI_MAX_RETRIES + 1):
            try:
                resp = requests.post(
                    OPENROUTER_BASE,
                    headers=self._headers(),
                    json=payload,
                    timeout=GEMINI_TIMEOUT,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]

                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                retryable = resp.status_code in (429, 500, 502, 503, 504)
                if not retryable or attempt == GEMINI_MAX_RETRIES:
                    logger.error("OpenRouter error: %s", last_error)
                    break
                time.sleep(GEMINI_RETRY_DELAY * (2 ** (attempt - 1)))

            except requests.Timeout as exc:
                last_error = exc
                if attempt == GEMINI_MAX_RETRIES:
                    break
                time.sleep(GEMINI_RETRY_DELAY * attempt)
            except Exception as exc:
                last_error = exc
                logger.exception("Unexpected error calling OpenRouter")
                break

        raise GeminiError(f"OpenRouter unavailable after retries: {last_error}")

    def generate_vision(self, prompt: str, file_bytes: bytes, mime_type: str) -> str:
        import base64
        b64 = base64.b64encode(file_bytes).decode()
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
        ]
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4096,
            "temperature": 0.1,
        }
        last_error = None
        for attempt in range(1, GEMINI_MAX_RETRIES + 1):
            try:
                resp = requests.post(
                    OPENROUTER_BASE,
                    headers=self._headers(),
                    json=payload,
                    timeout=60,
                )
                if resp.status_code == 200:
                    return resp.json()["choices"][0]["message"]["content"]
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in (429, 500, 502, 503, 504) or attempt == GEMINI_MAX_RETRIES:
                    break
                time.sleep(GEMINI_RETRY_DELAY * (2 ** (attempt - 1)))
            except Exception as exc:
                last_error = exc
                break
        raise GeminiError(f"Vision unavailable: {last_error}")


_GEMINI_CLIENT: GeminiClient | None = None
_GEMINI_FAILED_AT = 0.0
_RETRY_AFTER = 120.0


def get_gemini_client() -> GeminiClient:
    global _GEMINI_CLIENT, _GEMINI_FAILED_AT

    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT

    now = time.time()
    if _GEMINI_FAILED_AT and (now - _GEMINI_FAILED_AT) < _RETRY_AFTER:
        raise GeminiError("OpenRouter unavailable (retry window).")

    try:
        _GEMINI_CLIENT = GeminiClient()
        _GEMINI_FAILED_AT = 0.0
        return _GEMINI_CLIENT
    except GeminiError:
        _GEMINI_FAILED_AT = time.time()
        raise


def generate_with_gemini(prompt: str) -> str:
    return get_gemini_client().generate(prompt)


_VISION_NOT_LEGAL = "__NOT_LEGAL__"

def extract_text_with_vision(file_bytes: bytes, mime_type: str) -> str:
    prompt = (
        "Tu es un assistant juridique. Analyse ce document.\n\n"
        "ÉTAPE 1 — Vérifie si ce document appartient au domaine juridique ou professionnel :\n"
        "domaines acceptés : contrats, jugements, actes notariés, baux, licenciements, "
        "droit de la famille (divorce, garde, succession, pension), droit du travail, "
        "droit pénal, documents administratifs officiels, statuts d'entreprise, "
        "mises en demeure, plaintes, procurations, attestations légales.\n\n"
        "ÉTAPE 2 :\n"
        "- Si le document EST dans un de ces domaines → extrait tout le texte visible mot pour mot, "
        "sans résumer ni reformuler, en conservant la mise en page (titres, articles, paragraphes).\n"
        "- Si le document N'EST PAS dans ces domaines (photo personnelle, facture commerciale banale, "
        "image sans rapport juridique, etc.) → réponds UNIQUEMENT avec ce texte exact : "
        f'"{_VISION_NOT_LEGAL}"\n\n'
        "Réponds maintenant."
    )
    result = get_gemini_client().generate_vision(prompt, file_bytes, mime_type)
    if _VISION_NOT_LEGAL in result:
        raise ValueError("Ce document ne relève pas du domaine juridique. Je ne peux pas traiter ce cas.")
    return result
