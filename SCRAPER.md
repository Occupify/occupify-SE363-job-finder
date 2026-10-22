# Web Scraping & Ingestion Guide (SCRAPER.md)
## Course: SE363 – Software Engineering Project (UIT Autumn 2026-2027)
### Project: Multi-Platform Job Description Crawler & Parser (CrawlJD)

---

## 1. Overview & Architectural Principles

This document specifies the technical characteristics, network profiles, and optimal crawling strategies for the 13 viable recruitment portals in Vietnam (excluding defunct/unreachable domains: JobStreet VN and Joboko).

### Core Engine Stack
- **TLS Fingerprint Impersonation**: [`curl_cffi`](https://github.com/yifeikong/curl_cffi) using `impersonate="chrome124"` to prevent HTTP 403 blocks triggered by modern Web Application Firewalls (Cloudflare, AWS WAF).
- **Public REST API Clients**: Standard HTTP/JSON requests with session pooling for endpoints exposing open data.
- **HTML DOM Parsing**: `lxml` + `BeautifulSoup4` for rapid, zero-browser-overhead parsing.
- **Atomic Deduplication**: Redis set-based deduplication (`{source}:{original_id}`) before detail requests or database writes.
- **Pacing & Backoff**: Randomized jitter delays and exponential backoff on HTTP 429 / 5xx responses.

---

## 2. Ingestion Matrix Summary

| Platform | Category | Access Protocol | Anti-Bot Defense | Recommended Delay | Primary Target URL / Endpoint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VietnamWorks** | Tier 1 (Free / Open) | REST API (POST) | None on API | 0.5s – 1.0s | `https://ms.vietnamworks.com/job-search/v1.0/search` |
| **TopDev** | Tier 1 (Free / Open) | REST API (GET) | None on API | 0.5s – 1.0s | `https://api.topdev.vn/td/v2/jobs` |
| **CareerLink** | Tier 1 (Free / Open) | SSR HTML (GET) | None | 1.0s – 1.5s | `https://www.careerlink.vn/viec-lam/cntt-phan-mem/19` |
| **TimViec365** | Tier 1 (Free / Open) | SSR HTML (GET) | None | 1.0s – 1.5s | `https://timviec365.vn/viec-lam-it-phan-mem-c13v0` |
| **Glints** | Tier 1 (Free / Open) | SSR Next.js JSON | Cloudflare CDN | 1.0s – 2.0s | `https://glints.com/vn/opportunities/jobs/explore` |
| **123job** | Tier 1 (Free / Open) | SSR HTML (GET) | None | 1.0s – 2.0s | `https://123job.vn/tuyen-dung?k=IT` |
| **Ybox** | Tier 1 (Free / Open) | SSR HTML (GET) | Cloudflare (Passive) | 1.0s – 2.0s | `https://ybox.vn/tuyen-dung` |
| **ITviec** | Tier 2 (Rate Limited) | SSR HTML (GET) | Cloudflare (Passive) | 1.5s – 2.5s | `https://itviec.com/it-jobs?page={N}` |
| **TopCV** | Tier 2 (Rate Limited) | SSR HTML (GET) | Cloudflare WAF (403) | 1.5s – 2.5s | `https://www.topcv.vn/tim-viec-lam-cong-nghe-thong-tin-cr257` |
| **JobsGO** | Tier 2 (Rate Limited) | SSR HTML (GET) | Cloudflare WAF (403) | 1.5s – 2.5s | `https://jobsgo.vn/viec-lam.html?q=it` |
| **Vieclam24h** | Tier 2 (Rate Limited) | SSR HTML (GET) | `Crawl-delay: 5` | 3.0s – 5.0s | `https://vieclam24h.vn/tim-kiem-viec-lam-nhanh` |
| **CareerViet** | Tier 2 (Rate Limited) | SSR HTML (GET) | Cloudflare / Robots Disallow | 2.0s – 3.0s | `https://careerviet.vn/viec-lam/cntt-phan-mem-c26-vi.html` |
| **Indeed Vietnam** | Tier 3 (Strict Ban Risk) | SSR HTML (GET) | Cloudflare + Page 2 Auth Gate | 3.0s – 5.0s | `https://vn.indeed.com/jobs?q={keyword}&sort=date` |

---

## 3. Tier 1: Free to Get Data (Public API / Open SSR)

### 3.1. VietnamWorks (`vietnamworks.com`)
- **Protocol**: HTTP `POST` JSON REST API.
- **Endpoint**: `https://ms.vietnamworks.com/job-search/v1.0/search`
- **Required Headers**:
  ```http
  Content-Type: application/json
  Accept: application/json
  X-Source: Page-Container
  ```
- **Payload Structure**:
  ```json
  {
    "userId": 0,
    "query": "",
    "filter": [{"field": "groupJobFunctionsV3.groupJobFunctionV3Id", "value": "5"}],
    "ranges": [],
    "order": [{"field": "approvedOn", "value": "desc"}],
    "hitsPerPage": 50,
    "page": 0,
    "retrieveFields": [
      "jobId", "jobTitle", "companyName", "jobDescription", "jobRequirement",
      "prettySalary", "salaryMin", "salaryMax", "workingLocations", "skills",
      "approvedOn", "expiredOn", "alias", "jobLevelVI"
    ]
  }
  ```
- **Proper Crawling Method**:
  1. No headless browser needed. Query the search endpoint directly.
  2. Iterate `page` starting from `0`. Stop when `data` array is empty or max age is exceeded.
  3. Sort by `approvedOn: desc` for early cutoff on outdated postings.
  4. Reference implementation: [`VietnamWorksCrawler`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/SE363/CrawlJD/src/crawlers/vietnamworks.py).

---

### 3.2. TopDev (`topdev.vn`)
- **Protocol**: HTTP `GET` JSON REST API.
- **Endpoint**: `https://api.topdev.vn/td/v2/jobs?page={page}&page_size=50`
- **Headers**:
  ```http
  Accept: application/json
  User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36
  ```
- **Response Structure**:
  - `data`: List of job summaries containing `owned_id`, job title, company, salary, tags.
  - `meta`: Contains `current_page`, `last_page`, `total`.
  - Detail endpoint: `https://api.topdev.vn/td/v2/jobs/{owned_id}` or HTML detail page.
- **Proper Crawling Method**:
  1. Call the listing API sequentially with `page_size=50`.
  2. Check existing IDs in Redis before fetching detail JSON.
  3. Polite delay: 0.5s – 1.0s between pages.

---

### 3.3. Glints Vietnam (`glints.com/vn`)
- **Protocol**: HTTP `GET` SSR with Next.js state hydration.
- **Target URL**: `https://glints.com/vn/opportunities/jobs/explore?category=Software+Engineering&country=VN`
- **Data Location**: Inside `<script id="__NEXT_DATA__" type="application/json">`.
- **Extraction Method**:
  1. Fetch listing HTML with standard GET request.
  2. Parse the JSON inside the `__NEXT_DATA__` tag:
     ```python
     soup = BeautifulSoup(response.text, "lxml")
     script_tag = soup.find("script", id="__NEXT_DATA__")
     page_data = json.loads(script_tag.string)
     jobs = page_data["props"]["pageProps"]["initialData"]["jobs"]
     ```
  3. This completely eliminates the need for headless browser execution (Puppeteer/Playwright).

---

### 3.4. CareerLink (`careerlink.vn`)
- **Protocol**: HTTP `GET` SSR HTML.
- **Target URL**: `https://www.careerlink.vn/viec-lam/cntt-phan-mem/19?order=posted_date&sort=desc&page={page}`
- **Parsing**:
  - Listing items: `li.job-item` or `div.list-group-item`.
  - Links: `a.job-link` containing job ID in the path (e.g. `/viec-lam/.../{id}`).
- **Proper Crawling Method**:
  1. Fetch listing HTML, extract detail links.
  2. Check Redis deduplication.
  3. Fetch job detail pages with 1.0s – 1.5s delay.
  4. Reference implementation: [`CareerLinkCrawler`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/SE363/CrawlJD/src/crawlers/careerlink.py).

---

### 3.5. TimViec365 (`timviec365.vn`)
- **Protocol**: HTTP `GET` SSR HTML.
- **Target URL**: `https://timviec365.vn/viec-lam-it-phan-mem-c13v0?page={page}`
- **Parsing**:
  - Direct HTML with job title, company, salary, and requirements embedded in the list cards and detail pages.
- **Proper Crawling Method**:
  1. Iterate `page` parameter starting at 1.
  2. Standard headers and 1.0s delay are completely sufficient; no anti-bot challenges present.
  3. Reference implementation: [`TimViec365Crawler`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/SE363/CrawlJD/src/crawlers/timviec365.py).

---

### 3.6. 123job (`123job.vn`)
- **Protocol**: HTTP `GET` SSR HTML.
- **Target URL**: `https://123job.vn/tuyen-dung?k=IT&page={page}`
- **Note**: The legacy static path `/tuyen-dung-it-phan-mem` returns HTTP 404; use the search query parameter `?k=IT`.
- **Proper Crawling Method**:
  1. Query `https://123job.vn/tuyen-dung?k=IT&page={page}`.
  2. Parse job cards (`div.job__item`).
  3. Extract detail URLs and deduplicate.

---

### 3.7. Ybox (`ybox.vn`)
- **Protocol**: HTTP `GET` SSR HTML.
- **Target URL**: `https://ybox.vn/tuyen-dung?category=cong-nghe-thong-tin`
- **Proper Crawling Method**:
  1. Standard HTTP client with browser `User-Agent`.
  2. Extract article/job cards (`div.article-item` or `div.post`).
  3. Delay: 1.0s – 2.0s.

---

## 4. Tier 2: Rate-Limited but High Yield (Polite Delays & TLS Spoofing)

### 4.1. ITviec (`itviec.com`)
- **Anti-Bot Mechanism**: Cloudflare CDN (passive mode).
- **Target URL**: `https://itviec.com/it-jobs?page={page}`
- **Proper Crawling Method**:
  1. Use session headers with standard browser headers (`Accept-Language`, `User-Agent`).
  2. Ensure delays between page/detail fetches are at least 1.5s – 2.5s.
  3. Avoid parallel multi-threading against a single IP; sequential crawling with session re-use is highly reliable.
  4. Reference implementation: [`ITviecCrawler`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/SE363/CrawlJD/src/crawlers/itviec.py).

---

### 4.2. TopCV (`topcv.vn`)
- **Anti-Bot Mechanism**: Cloudflare WAF TLS Fingerprint Verification (returns HTTP 403 to raw Python `requests` or `urllib`).
- **Target URL**: `https://www.topcv.vn/tim-viec-lam-cong-nghe-thong-tin-cr257?sort=new&page={page}`
- **Proper Crawling Method**:
  1. **Must use TLS Fingerprint Impersonation**: Instantiate `curl_cffi.requests.Session(impersonate="chrome124")`.
  2. Add jitter delay between 1.5s and 2.5s.
  3. Do not run bursts exceeding 5 requests/sec or Cloudflare will trigger Turnstile interactive challenges.
  4. Parse job items (`div.job-item-search-result`).
  5. Reference implementation: [`TopCVCrawler`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/SE363/CrawlJD/src/crawlers/topcv.py).

---

### 4.3. JobsGO (`jobsgo.vn`)
- **Anti-Bot Mechanism**: Cloudflare WAF (returns HTTP 403 to non-browser TLS handshakes).
- **Target URL**: `https://jobsgo.vn/viec-lam.html?q=it+phan+mem&page={page}`
- **Proper Crawling Method**:
  1. Use `curl_cffi` with `chrome124` impersonation.
  2. Respect 1.5s – 2.5s intervals.
  3. Parse listing cards (`div.h-job-item`).

---

### 4.4. Vieclam24h (`vieclam24h.vn`)
- **Anti-Bot Mechanism**: Explicit robots.txt restriction: `Crawl-delay: 5`.
- **Target URL**: `https://vieclam24h.vn/tim-kiem-viec-lam-nhanh?career_ids[]=13&page={page}`
- **Proper Crawling Method**:
  1. Keep request pacing strictly between 3.0s and 5.0s.
  2. High-speed concurrency causes temporary HTTP 429 throttling.
  3. Maintain cookie jar in session.

---

### 4.5. CareerViet (`careerviet.vn`)
- **Anti-Bot Mechanism**: Cloudflare CDN; `robots.txt` specifies `Disallow: /`.
- **Target URL**: `https://careerviet.vn/viec-lam/cntt-phan-mem-c26-vi.html?page={page}`
- **Proper Crawling Method**:
  1. Provide standard browser headers (`Accept-Language`, `Referer`).
  2. Pace requests at 2.0s – 3.0s.
  3. Extract job cards (`div.job-item`).

---

## 5. Tier 3: Strict Anti-Bot & Sign-in Gate

### 5.1. Indeed Vietnam (`vn.indeed.com`)
- **Anti-Bot Mechanisms**:
  1. **TLS Fingerprint Inspection**: Blocks raw HTTP clients with HTTP 403.
  2. **Page 2 Sign-in Wall**: Appending `start=10` (page 2) triggers a mandatory 302 redirect to `secure.indeed.com/auth?branding=page-two-signin`.
  3. **Cloudflare Turnstile Captcha**: Triggers quickly if pagination is detected without human interaction signals.
- **Proper Crawling Strategy**:
  1. **Keyword Partitioning (Single-Page Ingestion)**: Instead of deep pagination on a single broad term, iterate over specific keywords from [`roles.json`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/SE363/CrawlJD/roles.json) (e.g. `python`, `golang`, `react`, `devops`) and ingest Page 1 (`start=0`) sorted by date (`&sort=date`).
  2. **Session Cookies**: Export authenticated cookies from a logged-in browser session into the crawler session to bypass the page-two signin gate.
  3. **Delays**: Minimum 3.0s – 5.0s delay between requests.
  4. Reference implementation: [`IndeedCrawler`](file:///run/media/tienvm/WORK/UIT_AUTUMN2026-2027/SE363/CrawlJD/src/crawlers/indeed.py).

---

## 6. Defensive Crawling Best Practices

1. **Atomic Deduplication**:
   - Always verify `redis.sismember("crawled_job_ids", f"{source}:{id}")` before dispatching a detail fetch. Detail pages account for >80% of network requests.
2. **Freshness & Early Pagination Cutoff**:
   - Sort by newest first. When encountering 2–3 consecutive pages where all jobs exceed `--max-age-days 30`, immediately break pagination for that source.
3. **Graceful Backoff**:
   ```python
   if resp.status_code in [429, 500, 502, 503, 504]:
       wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
       time.sleep(wait_time)
   ```
4. **Header Hygiene**:
   - Use standard desktop User-Agent strings.
   - Include realistic `Accept`, `Accept-Language: vi-VN,vi;q=0.9,en-US;q=0.8`, and platform-specific referers.
