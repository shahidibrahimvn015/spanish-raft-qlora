"""Small Spanish demo corpus, used when no PDFs are provided."""

# Sample corpus (Latin-1 safe so the built-in Helvetica font renders accents/ñ/¿).
SAMPLES = {
    "energia_solar.pdf": [
        "La energía solar fotovoltaica convierte la luz del sol en electricidad mediante células de silicio. Cada célula genera una pequeña corriente eléctrica cuando los fotones liberan electrones en el material semiconductor. Una placa solar típica combina entre sesenta y setenta y dos células conectadas en serie.",
        "El rendimiento de un panel solar comercial suele situarse entre el quince y el veinticuatro por ciento. Este valor depende de la temperatura: a mayor calor, menor eficiencia. Por eso los instaladores dejan un espacio de ventilación bajo los módulos para disipar el calor acumulado.",
        "El inversor es el componente que transforma la corriente continua producida por los paneles en corriente alterna, que es la que usan los electrodomésticos del hogar. Un inversor de cadena suele durar entre diez y quince años, mientras que los paneles pueden funcionar más de veinticinco años.",
        "Las baterías de litio permiten almacenar el excedente de energía generado durante el día para utilizarlo por la noche. La capacidad de una batería doméstica se mide en kilovatios hora, y una vivienda media necesita entre cinco y diez kilovatios hora para cubrir su consumo nocturno.",
        "En España, el autoconsumo con compensación de excedentes permite que el propietario reciba un descuento en la factura por la energía que vierte a la red. El trámite se gestiona con la distribuidora eléctrica y requiere un certificado de la instalación firmado por un técnico autorizado.",
        "El mantenimiento de una instalación solar es sencillo. Se recomienda limpiar los paneles dos veces al año con agua y un cepillo suave, revisar las conexiones eléctricas y comprobar la producción mediante la aplicación del inversor para detectar posibles averías a tiempo.",
        "La inclinación óptima de los paneles en la península ibérica ronda los treinta grados y deben orientarse hacia el sur. Una orientación hacia el este o el oeste reduce la producción anual alrededor de un quince por ciento, aunque reparte mejor la generación a lo largo del día.",
    ],
    "historia_imprenta.pdf": [
        "La imprenta de tipos móviles fue perfeccionada en Europa por Johannes Gutenberg alrededor del año 1450 en la ciudad de Maguncia. Su invento combinaba una prensa de tornillo, tinta oleosa y caracteres metálicos reutilizables fabricados con una aleación de plomo, estaño y antimonio.",
        "El primer gran libro impreso con esta técnica fue la Biblia de Gutenberg, terminada hacia 1455. Se imprimieron unos ciento ochenta ejemplares, cada uno de más de mil doscientas páginas. Hoy se conservan alrededor de cuarenta y ocho ejemplares completos o parciales en bibliotecas de todo el mundo.",
        "La imprenta llegó a España en la década de 1470. Los primeros talleres se establecieron en Valencia y Zaragoza, y en 1474 se publicó en Valencia Les trobes en lahors de la Verge Maria, considerado el primer libro impreso en la península ibérica.",
        "La difusión de la imprenta redujo drásticamente el precio de los libros. Antes de su aparición, un copista tardaba meses en reproducir un manuscrito, mientras que un taller de imprenta podía producir cientos de ejemplares en pocas semanas. Esto favoreció el aumento de la alfabetización.",
        "Durante la Reforma protestante, las imprentas fueron fundamentales para propagar las ideas de Martín Lutero. Sus textos en lengua alemana se imprimieron por miles y circularon por toda Europa en cuestión de meses, algo impensable en la época de los manuscritos.",
        "Para controlar la circulación de ideas, la Corona española estableció en 1558 un sistema de licencias previas de impresión. Ningún libro podía publicarse sin la autorización del Consejo de Castilla, y la Inquisición elaboraba listas de obras prohibidas conocidas como índices.",
        "En el siglo XIX, la invención de la prensa de vapor y de la linotipia aceleró todavía más la producción. Los periódicos de gran tirada se hicieron posibles, y con ellos nació la prensa de masas que transformó la política y la vida cotidiana en las ciudades.",
    ],
    "redes_neuronales.pdf": [
        "Una red neuronal artificial es un modelo matemático inspirado de forma muy simplificada en el cerebro. Está formada por capas de unidades llamadas neuronas, cada una de las cuales calcula una suma ponderada de sus entradas y le aplica una función de activación no lineal.",
        "El entrenamiento de una red neuronal consiste en ajustar sus pesos para minimizar una función de pérdida. El algoritmo de retropropagación calcula el gradiente de la pérdida respecto a cada peso, y el descenso de gradiente actualiza los pesos en la dirección que reduce el error.",
        "La tasa de aprendizaje controla el tamaño de cada paso del descenso de gradiente. Si es demasiado alta, el entrenamiento oscila o diverge; si es demasiado baja, el aprendizaje resulta lento y puede quedar atrapado en mínimos locales poco satisfactorios.",
        "El sobreajuste ocurre cuando el modelo memoriza los datos de entrenamiento y generaliza mal a datos nuevos. Para combatirlo se emplean técnicas como la regularización, el abandono de neuronas conocido como dropout, el aumento de datos y la parada temprana del entrenamiento.",
        "Las redes convolucionales se especializan en imágenes. Utilizan filtros que recorren la imagen para detectar bordes, texturas y formas, y reducen la dimensión mediante capas de agrupación. Gracias a ellas, la clasificación de imágenes superó el rendimiento humano en algunos conjuntos de prueba.",
        "La arquitectura Transformer, presentada en 2017, se basa en el mecanismo de atención, que permite al modelo ponderar la importancia de cada palabra respecto a las demás en una frase. Esta arquitectura es la base de los grandes modelos de lenguaje actuales.",
        "El ajuste fino con adaptadores de bajo rango, conocido como LoRA, congela los pesos originales del modelo y entrena únicamente pequeñas matrices adicionales. Así se reduce enormemente la memoria necesaria, lo que permite adaptar modelos grandes en tarjetas gráficas modestas.",
    ],
    "cocina_mediterranea.pdf": [
        "La dieta mediterránea se caracteriza por el consumo abundante de verduras, legumbres, frutas, cereales integrales y aceite de oliva virgen extra. El pescado y las aves se consumen con moderación, mientras que la carne roja y los dulces se reservan para ocasiones especiales.",
        "El aceite de oliva virgen extra es la principal fuente de grasa en esta forma de alimentación. Contiene ácido oleico y antioxidantes naturales llamados polifenoles. España es el mayor productor mundial, y la provincia de Jaén concentra una gran parte de la producción nacional.",
        "La paella valenciana auténtica se prepara con arroz de grano redondo, pollo, conejo, judía verde plana, garrofón, tomate, azafrán y aceite de oliva. Se cocina tradicionalmente al aire libre sobre fuego de leña de naranjo y se sirve directamente de la paellera.",
        "El gazpacho es una sopa fría de tomate maduro, pepino, pimiento, ajo, aceite de oliva, vinagre y sal. Nació en Andalucía como alimento refrescante para los jornaleros durante el verano, y hoy se sirve en todo el país como entrante ligero.",
        "Las legumbres como los garbanzos, las lentejas y las alubias aportan proteínas vegetales y fibra. Platos como el cocido madrileño o la fabada asturiana combinan legumbres con verduras y carnes, y tradicionalmente se preparaban a fuego lento durante varias horas.",
        "En 2010, la UNESCO reconoció la dieta mediterránea como Patrimonio Cultural Inmaterial de la Humanidad. El reconocimiento destaca no solo los alimentos, sino también las prácticas sociales como compartir la mesa, cocinar en familia y respetar las estaciones del año.",
        "Diversos estudios epidemiológicos han asociado esta dieta con menor riesgo de enfermedades cardiovasculares y diabetes de tipo dos. El estudio PREDIMED, realizado en España con más de siete mil participantes, mostró una reducción notable de eventos cardiovasculares.",
    ],
    "cambio_climatico.pdf": [
        "El cambio climático es la alteración a largo plazo de las temperaturas y los patrones del clima. Desde el siglo XIX, la principal causa son las actividades humanas, especialmente la quema de carbón, petróleo y gas, que libera dióxido de carbono y otros gases de efecto invernadero.",
        "Los gases de efecto invernadero retienen parte del calor que la Tierra emite hacia el espacio. El dióxido de carbono atmosférico ha pasado de unas doscientas ochenta partes por millón antes de la industrialización a más de cuatrocientas veinte partes por millón en la actualidad.",
        "La temperatura media global ha aumentado aproximadamente un grado y medio respecto a la época preindustrial. Este aumento provoca olas de calor más frecuentes, deshielo de glaciares y casquetes polares, y una subida del nivel del mar que amenaza a las ciudades costeras.",
        "El Acuerdo de París, adoptado en 2015, establece el objetivo de limitar el calentamiento global muy por debajo de dos grados centígrados, y de proseguir los esfuerzos para no superar un grado y medio. Cada país presenta sus propios compromisos de reducción de emisiones.",
        "La cuenca mediterránea es una de las regiones más vulnerables. Se prevén veranos más largos y secos, menor disponibilidad de agua y un mayor riesgo de incendios forestales. La agricultura de secano, como el olivar y la viña, deberá adaptarse a estas nuevas condiciones.",
        "Para reducir las emisiones es necesario sustituir los combustibles fósiles por energías renovables, mejorar la eficiencia energética de edificios y transportes, y proteger los bosques, que absorben dióxido de carbono. La electrificación del transporte es una de las medidas más importantes.",
        "Además de reducir emisiones, las sociedades deben adaptarse a los efectos que ya son inevitables. Esto incluye construir defensas costeras, rediseñar las ciudades con más zonas verdes y sombra, y desarrollar cultivos más resistentes a la sequía y al calor.",
    ],
}


def create_sample_pdfs(pdf_dir, log):
    from fpdf import FPDF
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for name, paragraphs in SAMPLES.items():
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, name.replace(".pdf", "").replace("_", " ").title())
        pdf.ln(4)
        pdf.set_font("Helvetica", size=12)
        for i, p in enumerate(paragraphs):
            pdf.multi_cell(0, 7, p)
            pdf.ln(3)
            if i == 3:  # force a second page so page metadata is exercised
                pdf.add_page()
        pdf.output(str(pdf_dir / name))
        log.info("Sample PDF creado: %s", name)
