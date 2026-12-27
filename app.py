import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Pindah Kerja', layout='wide')

@st.cache_resource
def load():
    return joblib.load('model.joblib')

b = load()
st.title('Prediksi Keinginan Pindah Kerja Peserta Pelatihan')
st.caption(f"Model: {b['name']} (hasil tuning)")

with st.form('input'):
    cols = st.columns(3)
    data = {}
    for i, c in enumerate(b['columns']):
        label = c.replace('_', ' ').title()
        with cols[i % 3]:
            if c in b['num']:
                data[c] = st.number_input(label, value=float(b['median'][c]), format='%.3f')
            else:
                data[c] = st.selectbox(label, b['options'][c])
    submit = st.form_submit_button('Prediksi')

if submit:
    X = pd.DataFrame([data])[b['columns']]
    pred = int(b['model'].predict(X)[0])
    proba = float(b['model'].predict_proba(X)[0, 1])
    if pred == 1:
        st.warning('Peserta diprediksi INGIN pindah kerja')
    else:
        st.success('Peserta diprediksi TIDAK ingin pindah kerja')
    st.metric('Skor kemungkinan pindah kerja', f'{proba:.1%}')
    st.progress(proba)

with st.expander('Performa model dan faktor berpengaruh'):
    st.dataframe(pd.DataFrame([b['metrics']]))
    st.bar_chart(pd.Series(b['importance'], name='Permutation importance'))
with st.expander('Penjelasan fitur'):
    st.write('Isian berisi profil peserta: kota, demografi, pendidikan, pengalaman, perusahaan, dan aktivitas pelatihan.')
