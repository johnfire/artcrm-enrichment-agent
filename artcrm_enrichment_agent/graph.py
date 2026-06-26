"""
Enrichment agent.

Fetches contacts missing website or email, searches the web for each,
optionally fetches the venue's own page, and writes whatever it finds
directly to the contact record.

Pipeline position: research → enrich → scout → outreach → followup
"""
import logging
import re

from langchain_core.messages import SystemMessage, HumanMessage

from .protocols import LanguageModel, WebSearcher, PageFetcher, ContactFetcher, ContactUpdater, RunStarter, RunFinisher
from .prompts import enrich_contact_prompt
from ._utils import parse_json_response

logger = logging.getLogger(__name__)

# Domains that are directories/maps/social — not the venue's own site.
# We skip fetching these because they won't have the venue's email.
_SKIP_FETCH_DOMAINS = re.compile(
    r"(google\.|facebook\.|instagram\.|yelp\.|tripadvisor\.|gelbeseiten\.|"
    r"yellowpages\.|booking\.|maps\.|wikipedia\.|openstreetmap\.)",
    re.IGNORECASE,
)


def _build_search_query(contact: dict) -> str:
    """Build a language-aware search query for a contact."""
    name = contact.get("name", "")
    city = contact.get("city", "")
    country = contact.get("country", "DE")

    if country in ("DE", "AT", "CH"):
        # German: target Impressum pages — that's where emails live
        return f"{name} {city} Impressum Kontakt"
    else:
        return f"{name} {city} contact website email"


def _candidate_urls(search_results: list[dict]) -> list[str]:
    """
    Pick URLs from search results that are likely the venue's own website.
    Returns up to 2, skipping known directory/social domains.
    """
    candidates = []
    for r in search_results:
        url = r.get("url", "")
        if url and not _SKIP_FETCH_DOMAINS.search(url):
            candidates.append(url)
        if len(candidates) >= 2:
            break
    return candidates


class _EnrichmentAgent:
    def __init__(
        self,
        llm: LanguageModel,
        web_search: WebSearcher,
        fetch_page: PageFetcher,
        fetch_contacts: ContactFetcher,
        update_contact: ContactUpdater,
        start_run: RunStarter,
        finish_run: RunFinisher,
    ):
        self._llm = llm
        self._web_search = web_search
        self._fetch_page = fetch_page
        self._fetch_contacts = fetch_contacts
        self._update_contact = update_contact
        self._start_run = start_run
        self._finish_run = finish_run

    def invoke(self, inputs: dict) -> dict:
        limit = inputs.get("limit", 50)
        run_id = self._start_run("enrichment_agent", {"limit": limit})
        enriched = 0
        not_found = 0
        errors = []

        try:
            contacts = self._fetch_contacts(limit=limit)
        except Exception as e:
            errors.append(f"fetch failed: {e}")
            contacts = []

        logger.info("enrichment: %d contacts to process", len(contacts))

        for contact in contacts:
            try:
                found = self._enrich_one(contact)
                if found:
                    enriched += 1
                else:
                    not_found += 1
                    self._update_contact(contact_id=contact["id"], status="cannot_find_more_data")
            except Exception as e:
                logger.warning("enrichment: unexpected error for contact %d — %s", contact["id"], e)
                errors.append(f"contact {contact['id']}: {e}")
                not_found += 1

        total = len(contacts)
        summary = (
            f"enrichment_agent: processed {total} contacts — "
            f"{enriched} enriched, {not_found} not found"
        )
        if errors:
            summary += f", {len(errors)} error(s)"

        self._finish_run(
            run_id, "completed", summary,
            {"total": total, "enriched": enriched, "not_found": not_found},
        )
        logger.info(summary)
        return {"summary": summary, "enriched_count": enriched, "not_found_count": not_found}

    def _enrich_one(self, contact: dict) -> bool:
        """
        Search and optionally fetch pages for one contact.
        Writes any found data directly to DB.
        Returns True if anything was written.
        """
        name = contact.get("name", "")
        city = contact.get("city", "")
        contact_id = contact["id"]
        missing_website = not contact.get("website")
        missing_email = not contact.get("email")

        query = _build_search_query(contact)

        try:
            search_results = self._web_search(query=query)
        except Exception as e:
            logger.warning("enrichment: search failed for %s — %s", name, e)
            return False

        if not search_results:
            logger.debug("enrichment: no results for %s / %s", name, city)
            return False

        # Fetch candidate pages to get actual email addresses (snippets rarely have them)
        page_texts = []
        for url in _candidate_urls(search_results):
            try:
                text = self._fetch_page(url)
                if text:
                    page_texts.append(f"[Page: {url}]\n{text[:2000]}")
            except Exception:
                pass

        # Ask LLM to extract what's missing
        system, user = enrich_contact_prompt(contact, search_results, page_texts)
        try:
            response = self._llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
            data = parse_json_response(response.content)
        except Exception as e:
            logger.warning("enrichment: LLM extraction failed for %s — %s", name, e)
            return False

        website = (data.get("website") or "").strip() or None
        email = (data.get("email") or "").strip() or None
        phone = (data.get("phone") or "").strip() or None

        # Only write fields that are actually missing — never overwrite existing data
        updates = {}
        if missing_website and website:
            updates["website"] = website
        if missing_email and email:
            updates["email"] = email
        if not contact.get("phone") and phone:
            updates["phone"] = phone

        if updates:
            self._update_contact(contact_id=contact_id, **updates)
            logger.info("enrichment: %s / %s → %s", name, city, updates)
            return True

        logger.debug("enrichment: nothing found for %s / %s", name, city)
        return False


def create_enrichment_agent(
    llm: LanguageModel,
    web_search: WebSearcher,
    fetch_contacts: ContactFetcher,
    update_contact: ContactUpdater,
    start_run: RunStarter,
    finish_run: RunFinisher,
    fetch_page: PageFetcher | None = None,
) -> _EnrichmentAgent:
    """
    Build and return an enrichment agent.

    Usage:
        agent = create_enrichment_agent(llm=..., web_search=..., fetch_page=..., ...)
        result = agent.invoke({"limit": 50})
        print(result["summary"])
    """
    if fetch_page is None:
        # No-op fallback so callers that haven't added fetch_page yet still work
        def fetch_page(url: str) -> str:
            return ""

    return _EnrichmentAgent(
        llm=llm,
        web_search=web_search,
        fetch_page=fetch_page,
        fetch_contacts=fetch_contacts,
        update_contact=update_contact,
        start_run=start_run,
        finish_run=finish_run,
    )
