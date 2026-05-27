#Emulador de pacientes
from llama_cpp import Llama

# Modelo cuantizado en GGUF
llm = Llama(
    model_path="./Pte3.gguf",
    n_ctx=2048,   # Probar 2048
    seed=1337,
    verbose=False,
    n_gpu_layers=-1
)

print("Paciente cargado. Escribe 'salir' para terminar.\n")

# Historial
historial = """
Eres un paciente realista.
Eres la paciente Anita.
Respondes SOLO lo que se te pregunta.
No inventas información.
Si no sabes algo, dices "no estoy seguro".
Mantienes consistencia en los síntomas.
No das explicaciones médicas, solo describes lo que sientes.

"""

while True:
    # Entrada del usuario
    user_input = input("Tú: ")
    if user_input.strip().lower() in ["salir", "terminar", "finalizar"]:
        print("Paciente: ¡Hasta pronto!")
        break

    # Agregar la nueva pregunta al historial
    historial += f"Q: {user_input}\nA:"

    # Generación con el modelo historial
    output = llm(
        historial,
        max_tokens=256,
        #temperature=0.5,     
        #top_p=0.9,           # controla diversidad
        repeat_penalty=1.1,  # evita que repita o divague
        stop=["Q:", "\n"],
        echo=False
    )

    # Extraer respuesta
    respuesta = output["choices"][0]["text"].strip()

    # Añadir la respuesta al historial
    historial += f" {respuesta}\n"

    print(f"Paciente: {respuesta}\n")
