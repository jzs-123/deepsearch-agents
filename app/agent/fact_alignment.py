"""只做可确定的数值、标准单位与 ISO 时点归一化；不猜实体或包装换算。"""

import re
import unicodedata
from datetime import datetime,timezone
from decimal import Decimal,InvalidOperation,localcontext


def text(value):
    return ' '.join(unicodedata.normalize('NFKC',value).split())


def instant(value):
    if not value:
        return ''
    parsed=datetime.fromisoformat(value.replace('Z','+00:00'))
    if parsed.tzinfo is None: parsed=parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def aligned(claim):
    unit=text(claim.unit)
    value=text(claim.value)
    if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?',value):
        value=value.replace(',','')
    factors={'kg':('g','1000'),'千克':('g','1000'),'g':('g','1'),'克':('g','1'),
             'mg':('g','0.001'),'毫克':('g','0.001'),'万元':('元','10000'),'元':('元','1'),
             '%':('%','1'),'百分比':('%','1')}
    try:
        number=Decimal(value)
        if not number.is_finite(): raise ValueError('数值必须有限')
        if abs(number.adjusted())>1000: raise ValueError('数值表示超出比较范围')
        canonical,factor=factors.get(unit,(unit,'1'))
        with localcontext() as context:
            context.prec=max(28,len(number.as_tuple().digits)+8)
            value=format((number*Decimal(factor)).normalize(),'f')
        unit=canonical
    except InvalidOperation:
        pass
    key=(text(claim.subject),text(claim.attribute),unit,text(claim.scope),instant(claim.observed_at))
    return key,value
