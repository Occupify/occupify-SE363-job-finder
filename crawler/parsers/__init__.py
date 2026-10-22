from crawler.parsers.base import BaseParser, clean_html, parse_salary_text
from crawler.parsers.vietnamworks import VietnamWorksParser
from crawler.parsers.itviec import ITviecParser
from crawler.parsers.topcv import TopCVParser
from crawler.parsers.careerlink import CareerLinkParser
from crawler.parsers.timviec365 import TimViec365Parser
from crawler.parsers.indeed import IndeedParser
from crawler.parsers.topdev import TopDevParser
from crawler.parsers.glints import GlintsParser
from crawler.parsers.careerviet import CareerVietParser
from crawler.parsers.jobsgo import JobsGOParser
from crawler.parsers.vieclam24h import Vieclam24hParser
from crawler.parsers.job123 import OneTwoThreeJobParser
from crawler.parsers.ybox import YboxParser

__all__ = [
    "BaseParser",
    "clean_html",
    "parse_salary_text",
    "VietnamWorksParser",
    "ITviecParser",
    "TopCVParser",
    "CareerLinkParser",
    "TimViec365Parser",
    "IndeedParser",
    "TopDevParser",
    "GlintsParser",
    "CareerVietParser",
    "JobsGOParser",
    "Vieclam24hParser",
    "OneTwoThreeJobParser",
    "YboxParser",
]
