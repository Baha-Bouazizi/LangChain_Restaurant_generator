# langchain_helper.py
import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

# ────────────────────── CHARGEMENT DU TOKEN HF ──────────────────────
load_dotenv()  # charge les variables depuis .env

hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not hf_token:
    raise ValueError("HUGGINGFACEHUB_API_TOKEN is not set in .env")

os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

# ────────────────────── LLM ──────────────────────
endpoint = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    temperature=0.75,
    max_new_tokens=512,
    top_p=0.9,
    repetition_penalty=1.1,
)

llm = ChatHuggingFace(llm=endpoint)
parser = StrOutputParser()

# ────────────────────── 1. Nom du restaurant ──────────────────────
name_prompt = ChatPromptTemplate.from_template(
    "I want to open a luxury restaurant specializing in {cuisine} cuisine. "
    "Suggest only one very elegant, sophisticated and memorable name. "
    "Answer with the name only, no quotes, no explanation."
)
name_chain = name_prompt | llm | parser

# ────────────────────── 2. Menu (5 plats) ──────────────────────
menu_prompt = ChatPromptTemplate.from_template(
    "You are the executive chef of the luxury restaurant '{restaurant_name}' "
    "specializing in {cuisine} cuisine.\n"
    "Create exactly 5 signature dishes. Format: one dish per line, "
    "name in bold followed by ' – ' and a very short elegant description.\n"
    "Example:\n**Lobster Bisque Royale** – Velvety bisque infused with saffron and cognac"
)
menu_chain = menu_prompt | llm | parser

# ────────────────────── 3. Slogan ──────────────────────
slogan_prompt = ChatPromptTemplate.from_template(
    "Create a short, elegant and luxurious slogan (maximum 10 words) "
    "in French or English for the high-end {cuisine} restaurant '{restaurant_name}'."
)
slogan_chain = slogan_prompt | llm | parser

# ────────────────────── CHAÎNE COMPLÈTE LCEL ──────────────────────
chain = (
    # Étape 1 : transforme la string en dict
    RunnableLambda(lambda cuisine: {"cuisine": cuisine.strip().title()})

    # Étape 2 : génère le nom du restaurant
    | RunnablePassthrough.assign(restaurant_name=name_chain)

    # Étape 3 : génère menu + slogan en parallèle (en utilisant le nom généré)
    | RunnablePassthrough.assign(
        menu=lambda x: menu_chain.invoke({
            "cuisine": x["cuisine"],
            "restaurant_name": x["restaurant_name"]
        }),
        slogan=lambda x: slogan_chain.invoke({
            "cuisine": x["cuisine"],
            "restaurant_name": x["restaurant_name"]
        })
    )
)

# Test rapide (décommenter pour tester dans le terminal)
# if __name__ == "__main__":
#     result = chain.invoke("Tunisian")
#     print(result)
