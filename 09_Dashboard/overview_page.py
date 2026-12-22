import html

import streamlit as st
import pandas as pd
from PIL import Image

import data_access as data
from ui import badge, chips, error, hero, section_card, stat_card


def render():
    hero('Sketch recognition', 'Explore how the project recognizes hand-drawn sketches and groups similar drawings.')
    try:
        with st.spinner('Reading project artifacts…'):
            names, metadata, sizes, artifacts = data.overview()
        st.subheader('Sketch classes')
        chips(names)
        st.subheader('Dataset splits')
        for column, (name, size) in zip(st.columns(3), sizes.items()):
            with column:
                stat_card({'train': 'Training', 'val': 'Validation', 'test': 'Test'}[name], f'{size:,}')
        counts, examples = data.overview_data()
        st.subheader('Class distribution by split')
        distribution = pd.DataFrame({'Class': names, 'Training': counts[0], 'Validation': counts[1], 'Test': counts[2]}).set_index('Class')
        st.bar_chart(distribution, stack=False)
        st.subheader('Representative training examples')
        st.caption("The 4 training images whose HOG features are nearest (Euclidean) to that class's mean HOG vector.")
        for start in range(0, len(names), 2):
            for column, name, images in zip(st.columns(2), names[start:start + 2], examples[start:start + 2]):
                with column:
                    st.markdown(f'**{name}**')
                    st.image([Image.fromarray(image.astype('uint8')).resize((84, 84), Image.Resampling.NEAREST)
                              for image in images], width=84)
        st.subheader('Selected model')
        values = [('Algorithm', metadata['algorithm']), ('Features', metadata['feature_type']),
                  ('Test accuracy', f"{metadata['test_accuracy']:.4f}"),
                  ('Test macro F1', f"{metadata['test_macro_f1']:.4f}")]
        for column, (label, value) in zip(st.columns(4), values):
            with column:
                stat_card(label, value)
        st.subheader('Explore the project')
        descriptions = [('Image prediction', 'Choose a classifier, see cluster assignments, or detect several sketches.'),
                        ('Feature visualization', 'See the exact preprocessing and HOG features.'),
                        ('Batch prediction', 'Process multiple images and export results.'),
                        ('Prediction history', 'Review this session’s predictions.'),
                        ('Model comparison', 'Compare test results, cross-validation and recorded configurations.'),
                        ('K-Means clustering', 'Explore clusters and locate an uploaded sketch.')]
        for start in range(0, len(descriptions), 3):
            for column, (title, description) in zip(st.columns(3), descriptions[start:start + 3]):
                with column:
                    section_card(title, description)
        available = sum(value is True or value == 'on demand' for value in artifacts.values())
        with st.expander(f'Artifact availability · {available} of {len(artifacts)} available'):
            for name, present in artifacts.items():
                st.markdown(f'{html.escape(name)} &nbsp; {badge(present)}', unsafe_allow_html=True)
    except Exception as exc:
        error(exc)


if __name__ == '__main__':
    render()
