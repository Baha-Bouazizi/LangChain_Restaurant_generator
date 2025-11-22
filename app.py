# app.py
import streamlit as st
from lang_chain_helper import chain

st.set_page_config(page_title="Restaurant de Luxe", page_icon="🍽️", layout="centered")

st.title("🍽️ Générateur de Restaurant de Luxe")

st.markdown(
    "Entrez une cuisine et laissez l’IA créer instantanément un restaurant haut de gamme  \n"
    "avec son **nom**, son **menu signature** et son **slogan élégant**."
)

cuisine = st.text_input("Quelle cuisine ?", value="Tunisian", help="Ex: Japanese, Lebanese, Peruvian, Indian…")

if st.button("✨ Générer mon restaurant", type="primary", use_container_width=True):
    with st.spinner("Création du restaurant en cours…"):
        result = chain.invoke(cuisine)

    st.success(f"**{result['restaurant_name']}**")
    st.caption(f"*{result['slogan']}*")

    st.markdown("### 🍴 Menu Signature")
    for ligne in result["menu"].strip().split("\n"):
        if ligne.strip():
            st.write(f"• {ligne.strip()}")

    st.markdown("---")
    if st.button("🔄 Générer un autre avec la même cuisine"):
        st.rerun()

else:
    st.info("👈 Tape une cuisine et clique sur le bouton bleu !")