"""Optional promotion filtering when an explicit marketing message ends with an opt-out footer."""
import re

from sms_text import normalize

OFFER = re.compile(r"促销|优惠券|折扣|清仓|特惠|抢购|代金券|领券|免单|满\s*\d+\s*元?\s*减|(?:\d+(?:\.\d+)?|[一二三四五六七八九]{1,2})\s*折")
FOOTER = re.compile(r"(?:回复\s*(?:td|t|n)?\s*退订|退订\s*(?:请)?\s*(?:回复|回)\s*(?:td|t|n))[\s。.!！,，;；】\]]*$", re.I)


def promotion_body(text):
    value = normalize(text)
    footer = FOOTER.search(value)
    if footer is None:
        return None
    body = value[:footer.start()].rstrip(" ,，;；:：【[")
    return body if OFFER.search(body) else None
