from crawler.parsers.base import BaseParser, clean_html, parse_salary_text
from crawler.parsers.vietnamworks import VietnamWorksParser
from crawler.parsers.topdev import TopDevParser
from crawler.parsers.careerviet import CareerVietParser
from crawler.parsers.glints import GlintsParser
from crawler.parsers.careerlink import CareerLinkParser
from crawler.parsers.ybox import YboxParser
from crawler.parsers.job3s import Job3sParser
from crawler.parsers.joboko import JobokoParser
from crawler.parsers.devwork import DevworkParser
from crawler.parsers.aniday import AnidayParser

__all__ = [
    "BaseParser",
    "clean_html",
    "parse_salary_text",
    "VietnamWorksParser",
    "TopDevParser",
    "CareerVietParser",
    "GlintsParser",
    "CareerLinkParser",
    "YboxParser",
    "Job3sParser",
    "JobokoParser",
    "DevworkParser",
    "AnidayParser",
]
