from ultralytics import YOLO

# Nombre del proyecto
print("===== Proyecto SafetyAI =====")


# Función para detectar los objetos de la carretera
def detect_objects_on_road():
    modelo = YOLO("yolov8n.pt")

    resultados = modelo(
        source="imagen.png",
        save=True,
        conf=0.5
    )

    return modelo, resultados


# Función para analizar los objetos detectados
def analyze_objects(modelo, resultados):

    usuarios_carretera = [
        "person",
        "bicycle",
        "car",
        "bus",
        "truck",
        "train"
    ]

    print("\nUsuarios de la carretera detectados:\n")

    encontrados = False

    for resultado in resultados:
        for caja in resultado.boxes:

            clase = int(caja.cls[0])
            confianza = float(caja.conf[0])
            nombre = modelo.names[clase]

            if nombre in usuarios_carretera:
                encontrados = True

                print(
                    "Objeto:",
                    nombre,
                    "| Confianza:",
                    round(confianza * 100, 2),
                    "%"
                )

    if not encontrados:
        print("No se detectaron usuarios de la carretera.")


# Programa principal
def main():

    modelo, resultados = detect_objects_on_road()

    analyze_objects(modelo, resultados)


if __name__ == "__main__":
    main()