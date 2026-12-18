import streamlit as st


def apply_dashboard_style():

    st.markdown(
        """
        <style>

        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
        }

        header[data-testid="stHeader"] {
            display: none;
        }

        .stAppDeployButton {
            display: none;
        }

        .stTabs [role="tab"] {
            font-weight: 500;
        }

        hr {
            margin-top: 1rem !important;
            margin-bottom: 1rem !important;
        }

        </style>
    """,
        unsafe_allow_html=True,
    )
