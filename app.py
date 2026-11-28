"""Streamlit dashboard for the independent synthetic-data implementation."""
import streamlit as st
from core import generate, score, summarize, SIGNALS

st.set_page_config(page_title='Insider Threat Monitor', page_icon='🛡️', layout='wide')

@st.cache_data
def load(seed):
    data, people, labels = generate(seed)
    daily = score(data)
    return daily, labels

st.title('Insider Threat Monitor')
st.caption('Synthetic-data prototype • independent rebuild • analyst review only')
with st.sidebar:
    st.header('Review controls')
    seed = st.number_input('Synthetic data seed', 0, 99999, 42)
    daily, labels = load(int(seed))
    departments = st.multiselect('Department', sorted(daily.department.unique()), sorted(daily.department.unique()))
    show_truth = st.checkbox('Show synthetic scenario labels')
    st.info('A risk score is a triage signal, not proof of wrongdoing.')

view = daily[daily.department.isin(departments)]
if view.empty:
    st.warning('Select at least one department.')
    st.stop()
users = summarize(view)
a, b, c, d = st.columns(4)
a.metric('Employees', len(users))
b.metric('Review days', view.date.nunique())
c.metric('High priority', int(users.level.eq('High').sum()))
d.metric('Medium priority', int(users.level.eq('Medium').sum()))
overview, drilldown, methodology = st.tabs(['Investigation queue', 'Employee details', 'Method and limitations'])
with overview:
    st.subheader('Ranked investigation queue')
    table = users.merge(labels, on='user_id') if show_truth else users
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.bar_chart(users.set_index('user_id')[['risk', 'behaviour_risk']].head(15))
    st.download_button('Export investigation queue', table.to_csv(index=False), 'investigation_queue.csv', 'text/csv')
with drilldown:
    selected = st.selectbox('Employee', users.user_id)
    records = view[view.user_id.eq(selected)].sort_values('date')
    st.line_chart(records.set_index('date')[['risk', 'behaviour_risk']])
    st.subheader('Highest-risk days and explanations')
    st.dataframe(records.nlargest(10, 'risk')[['date', 'risk', 'behaviour_risk', 'ticket', 'reasons'] + SIGNALS], hide_index=True)
    st.line_chart(records.set_index('date')['anomaly_score'])
with methodology:
    st.markdown('''**Pipeline:** seeded synthetic daily activity → personal baseline → robust deviations → ticket and peer adjustment → weighted risk → ranked queue.
    
Isolation Forest is fitted on baseline features and shown as a separate anomaly signal. Ground-truth scenario labels are used for evaluation, never scoring.
    
This is an independent simplified reconstruction, not the original faculty scoring engine. All data are fabricated. It does not ingest real audit logs, enforce access controls, or establish employee intent. Synthetic evaluation does not establish real-world accuracy.''')
