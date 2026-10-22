from crawler.crawlers.base import BaseCrawler
from crawler.crawlers.vietnamworks import VietnamWorksCrawler
from crawler.crawlers.itviec import ITviecCrawler
from crawler.crawlers.topcv import TopCVCrawler
from crawler.crawlers.careerlink import CareerLinkCrawler
from crawler.crawlers.timviec365 import TimViec365Crawler
from crawler.crawlers.indeed import IndeedCrawler

__all__ = [
    "BaseCrawler",
    "VietnamWorksCrawler",
    "ITviecCrawler",
    "TopCVCrawler",
    "CareerLinkCrawler",
    "TimViec365Crawler",
    "IndeedCrawler",
]
