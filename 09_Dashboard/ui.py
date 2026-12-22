"""Reusable dashboard presentation components."""
import html
import logging
from pathlib import Path

import streamlit as st

logger = logging.getLogger(__name__)


def setup():
    st.markdown("""<style>
    .block-container {max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem;}
    h1, h2, h3 {letter-spacing: -0.025em;}
    .card {background: #f2f6fa; border: 1px solid #dce6ee; border-radius: 12px;
           padding: 1rem; margin-bottom: .7rem; min-height: 90px;}
    .card-label {color: #486274; font-size: .85rem;}
    .card-value {color: #182c3a; font-size: 1.25rem; font-weight: 650;}
    .chip {display: inline-block; background: #e5f2f5; color: #145369;
           border-radius: 999px; padding: .35rem .75rem; margin: .2rem;}
    .badge {border-radius: 999px; padding: .15rem .55rem; font-size: .8rem;}
    .available {background: #dff3e7; color: #145b36;}
    .missing {background: #fce9e4; color: #893a29;}
    .ondemand {background: #e5f2f5; color: #145369;}
    </style>""", unsafe_allow_html=True)


def hero(title, description):
    st.title(title)
    st.write(description)


def stat_card(label, value, detail=''):
    st.markdown(
        f'<div class="card"><div class="card-label">{html.escape(str(label))}</div>'
        f'<div class="card-value">{html.escape(str(value))}</div>'
        f'<div class="card-label">{html.escape(str(detail))}</div></div>',
        unsafe_allow_html=True,
    )


def section_card(title, description):
    st.markdown(
        f'<div class="card"><div class="card-value">{html.escape(title)}</div>'
        f'<div class="card-label">{html.escape(description)}</div></div>',
        unsafe_allow_html=True,
    )


def chips(items):
    st.markdown(''.join(f'<span class="chip">{html.escape(str(item))}</span>'
                        for item in items), unsafe_allow_html=True)


def badge(available):
    if available == 'on demand':
        return '<span class="badge ondemand">Downloads on first use</span>'
    status = 'available' if available else 'missing'
    return f'<span class="badge {status}">{status.title()}</span>'


def friendly_error(exc):
    """Return a safe message; exception details remain in server logs."""
    if hasattr(exc, 'user_message'):
        logger.error('Model file unavailable: %s', exc.user_message)
        return exc.user_message
    logger.error('Dashboard operation failed', exc_info=(type(exc), exc, exc.__traceback__))
    if isinstance(exc, FileNotFoundError) and exc.filename:
        import data_access
        try:
            relative = Path(exc.filename).relative_to(data_access.BASE_DIR)
            return f'Required file is unavailable: {relative.as_posix()}.'
        except ValueError:
            pass
    from preprocessing import InvalidImageError
    if isinstance(exc, InvalidImageError):
        message = str(exc)
        if '10 MB file limit' in message:
            return 'Image exceeds the 10 MB file limit.'
        if '25 megapixel' in message:
            return 'Image exceeds the 25 megapixel limit.'
        if 'PNG, JPEG, BMP, or WebP' in message:
            return 'Use a PNG, JPEG, BMP, or WebP image.'
        if 'Unsupported image mode' in message:
            return 'Unsupported colour mode (for example CMYK). Save the image as RGB and try again.'
        return 'This file could not be read as an image.'
    return 'This result is unavailable. Check the required artifacts and try again.'


def error(exc):
    st.error(friendly_error(exc))
