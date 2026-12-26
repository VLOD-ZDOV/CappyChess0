package com.capablanca.chess.engine

enum class TheoryCategory(val label: String) {
    ALL("Все"),
    MAIN("Главные"),
    SHARP("Атака"),
    DEFENSE("Защита"),
    TRAP("Ловушки")
}

data class OpeningEntry(
    val code: String,
    val variant: Variant,
    val category: TheoryCategory,
    val title: String,
    val subtitle: String,
    val evalLabel: String,
    val movesUci: List<String>,
    val notation: String,
    val keyPly: Int,
    val idea: String,
    val tactics: String
)

object OpeningTheoryRepository {

    val entries: List<OpeningEntry> = listOf(
        // ==================== CAPABLANCA: MAIN (10) ====================
        OpeningEntry(
            code = "C01",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Канцлерский классик",
            subtitle = "1. f4 — главный дебют по оценке FSF NNUE",
            evalLabel = "+0.38",
            movesUci = listOf("f2f4", "d7d6", "i1h3", "i8h6", "e2e4", "f7f5", "b1c3", "e7e5", "g1e3", "g8e6", "d2d3", "h6g4"),
            notation = "1. f4 d6 2. Nh3 Nh6 3. e4 f5 4. Nc3 e5 5. Be3 Be6 6. d3 Ng4",
            keyPly = 5,
            idea = "В 10×8 король стоит на f1, поэтому 1. f4 безопасно строит мощный королевский центр e4+f4. Вторым ходом 2. Nh3 сразу защищает слабое поле i2 и освобождает фланг для канцлера h1.",
            tactics = "Чёрным критично ответить 2... Nh6 (прикрыть i7) и подорвать центр ходами f5 и e5. На 5. Be3 точная реакция 6... Ng4 с разменом активного слона белых."
        ),
        OpeningEntry(
            code = "C02",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Центральный таран и клещи g4",
            subtitle = "1. d4 Nh6 2. e4 d6 3. g4!",
            evalLabel = "+0.32",
            movesUci = listOf("d2d4", "i8h6", "e2e4", "d7d6", "g2g4", "c7c5", "f2f3", "f7f5", "e4f5", "g8c4", "d1e2", "c4e2"),
            notation = "1. d4 Nh6 2. e4 d6 3. g4 c5 4. f3 f5 5. e×f5 Bc4+ 6. Be2 B×e2+",
            keyPly = 5,
            idea = "Ход 1. d4 мгновенно угрожает A×i7 и заставляет чёрных увести коня на край (1... Nh6). Белые захватывают центр 2. e4 и зажимают фланг ходом 3. g4!, затем укрепляются 4. f3.",
            tactics = "Контригра чёрных строится на подрывах c5 и f5 с шахом 5... Bc4+, разменивающим чернопольного слона белых. Важно держать короля в безопасности до рокировки."
        ),
        OpeningEntry(
            code = "C03",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Система Архиепископа",
            subtitle = "1. d3 — хит нейросети 9.0 и манёвр Ch2",
            evalLabel = "+0.30",
            movesUci = listOf("d2d3", "h7h6", "f2f4", "d7d6", "h2h3", "g7g6", "e2e4", "f7f5", "g2g4", "i8g7", "h1h2", "f5e4"),
            notation = "1. d3 h6 2. f4 d6 3. h3 g6 4. e4 f5 5. g4 Ng7 6. Ch2 f×e4",
            keyPly = 10,
            idea = "Немедленный ультиматум полю i7 вынуждает чёрных сыграть 1... h6!. Белые профилактически защищают своё i2 (3. h3), накатывают f4–e4–g4 и подключают канцлера подъёмом 6. Ch2!!.",
            tactics = "Если чёрные отвечают шаблонно (1... g6?? вместо 1... h6!), следует немедленный тактический удар 2. A×i7! с вилкой на ладью j8 и канцлера h8 (см. CT1)."
        ),
        OpeningEntry(
            code = "C04",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Классический центр",
            subtitle = "1. e4 e5 с выходом Архиепископа на f4",
            evalLabel = "+0.17",
            movesUci = listOf("e2e4", "e7e5", "b1c3", "b8c6", "d2d3", "h7h6", "f2f4", "e5f4", "c1f4", "g7g6"),
            notation = "1. e4 e5 2. Nc3 Nc6 3. d3 h6 4. f4 e×f4 5. A×f4 g6",
            keyPly = 8,
            idea = "Классическая борьба за 4-вертикальный центр d–g. Ход 3. d3 заставляет чёрных потратить темп на 3... h6 (защита от A×i7), после чего белые подрывают центр 4. f4!.",
            tactics = "Ключевой ресурс 5. A×f4!!: архиепископ с темпом захватывает центральный форпост, одновременно работая по диагонали h2–b8 и угрожая вилками на d5, c7 и e6."
        ),
        OpeningEntry(
            code = "C05",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Фланговая атака h4 в Классике",
            subtitle = "1. e4 e5 2. Nc3 Nc6 3. d3 h6 4. h4!",
            evalLabel = "+0.16",
            movesUci = listOf("e2e4", "e7e5", "b1c3", "b8c6", "d2d3", "h7h6", "h2h4", "d7d6", "i1h3", "d8h4", "g1i3", "h4d8"),
            notation = "1. e4 e5 2. Nc3 Nc6 3. d3 h6 4. h4 d6 5. Nh3 B×h4 6. Bi3 Bd8",
            keyPly = 10,
            idea = "Белые толкают 4. h4!, отнимая поле g5 и расчищая линию h для канцлера. Готовится длинная рокировка (f1→c1 с выходом ладьи на d1) и атака на королевском фланге.",
            tactics = "Жертва пешки на 5... B×h4 временная: ответ 6. Bi3! отгоняет слона обратно на d8, захватывая длинную диагональ и темпы развития."
        ),
        OpeningEntry(
            code = "C06",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Щит Коня (гипермодернизм)",
            subtitle = "1. Nh3 — профилактика i2 и прыжок Nf4",
            evalLabel = "+0.16",
            movesUci = listOf("i1h3", "e7e5", "e2e4", "d7d6", "f2f4", "e5f4", "h3f4", "f7f5", "b1c3", "b8c6"),
            notation = "1. Nh3 e5 2. e4 d6 3. f4 e×f4 4. N×f4 f5 5. Nc3 Nc6",
            keyPly = 6,
            idea = "Чисто капабланковский дебют: с 1-го хода снимается проблема поля i2 без пешечных ослаблений. После 3. f4 e×f4 конь с темпом врывается на сильное поле 4. N×f4!.",
            tactics = "Открытая линия f идеально подходит канцлеру h1, а конь на f4 давит на d5 и g6. Чёрным важно контратаковать ходом 4... f5."
        ),
        OpeningEntry(
            code = "C07",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Дебют Ферзевого Коня",
            subtitle = "1. Nc3 e5 2. e4 d6 3. h3 — выпад Bg4",
            evalLabel = "+0.22",
            movesUci = listOf("b1c3", "e7e5", "e2e4", "d7d6", "h2h3", "b8c6", "d2d3", "g7g5", "d1g4", "f7f5", "g4f5"),
            notation = "1. Nc3 e5 2. e4 d6 3. h3 Nc6 4. d3 g5 5. Bg4 f5 6. B×f5",
            keyPly = 8,
            idea = "Гибкое развитие ферзевого коня с контролем d5/e4. Профилактика 3. h3 страхует i2, а на агрессивное 4... g5 белые встречают его встречным ударом слона 5. Bg4!.",
            tactics = "После 5... f5 6. B×f5 белые вскрывают диагонали вокруг короля чёрных и получают сильную фигурную игру."
        ),
        OpeningEntry(
            code = "C08",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Ранний подрыв f4 + h4 в 1. e4 e5",
            subtitle = "1. e4 e5 2. d3 h6 3. f4 e×f4 4. h4!",
            evalLabel = "+0.09",
            movesUci = listOf("e2e4", "e7e5", "d2d3", "h7h6", "f2f4", "e5f4", "h2h4", "g7g6", "i1h3", "i8g7", "b1c3", "d7d6"),
            notation = "1. e4 e5 2. d3 h6 3. f4 e×f4 4. h4 g6 5. Nh3 Ng7 6. Nc3 d6",
            keyPly = 6,
            idea = "Вместо немедленного 5. A×f4 белые не спешат отыгрывать пешку, а фиксируют королевский фланг ходом 4. h4!, не давая чёрным укрепить f4 путём g5.",
            tactics = "Конь Nh3 быстро отыгрывает пешку на f4 с идеальной гармонией фигур и свободными линиями для слонов и канцлера."
        ),
        OpeningEntry(
            code = "C09",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Канцлерский строй против d5",
            subtitle = "1. f4 d5 2. Nh3 Nd7 3. d3 h6 4. Nd2",
            evalLabel = "+0.40",
            movesUci = listOf("f2f4", "d7d5", "i1h3", "b8d7", "d2d3", "h7h6", "b1d2", "g7g6", "c2c4", "e7e6"),
            notation = "1. f4 d5 2. Nh3 Nd7 3. d3 h6 4. Nd2 g6 5. c4 e6",
            keyPly = 8,
            idea = "Если чёрные отвечают на 1. f4 плотным 1... d5, белые не лезут на рожон, а спокойно защищают i2 (2. Nh3), провоцируют 3... h6 и подрывают центр ходом 5. c4!.",
            tactics = "Гибкое 4. Nd2 освобождает поле c4 и готовит перевод коня на f3 с контролем ключевого центрального пункта e5."
        ),
        OpeningEntry(
            code = "C10",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.MAIN,
            title = "Фланговая Профилактика",
            subtitle = "1. h3 — надёжная база перед d3 и g4",
            evalLabel = "+0.02",
            movesUci = listOf("h2h3", "e7e5", "d2d3", "h7h6", "g2g4", "g7g5", "e2e4", "b8c6", "b1c3", "c6e7"),
            notation = "1. h3 e5 2. d3 h6 3. g4 g5 4. e4 Nc6 5. Nc3 Ne7",
            keyPly = 4,
            idea = "Спокойный, тягучий стратегический дебют (самые длинные партии в архиве): белые первым же ходом закрывают i2 и переводят игру в манёвренный миттельшпиль с пространством на g4.",
            tactics = "При закрытой структуре g4/g5 обе стороны борются за прорывы f4 и d4, а также за выгодные стоянки для архиепископов."
        ),

        // ==================== CAPABLANCA: ATTACK & GAMBITS (9) ====================
        OpeningEntry(
            code = "C11",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Королевский гамбит 10×8",
            subtitle = "1. e4 e5 2. f4 e×f4 3. h4! и прыжок Cf2",
            evalLabel = "0.00",
            movesUci = listOf("e2e4", "e7e5", "f2f4", "e5f4", "h2h4", "f7f5", "i1h3", "f5e4", "b1c3", "i8h6", "d2d3", "b8c6", "h1f2", "e4e3"),
            notation = "1. e4 e5 2. f4 e×f4 3. h4 f5 4. Nh3 f×e4 5. Nc3 Nh6 6. d3 Nc6 7. Cf2 e3",
            keyPly = 12,
            idea = "Самый зрелищный острый гамбит 10×8 с полным динамическим равенством. Ход 3. h4! пресекает удержание пешки путём ...g5 и вскрывает игру на обоих флангах.",
            tactics = "Бриллиант варианта — прыжок канцлера 7. Ch1–f2!!: защищает короля, атакует центр и готовит штурм по вертикали f. Ошибка любой стороны ведёт к прямому мату."
        ),
        OpeningEntry(
            code = "C12",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Жертва Муцио 10×8 (5. N×g5!)",
            subtitle = "1. e4 e5 2. f4 e×f4 3. Nh3 g5 4. Bd4 f6 5. N×g5!",
            evalLabel = "−0.09",
            movesUci = listOf("e2e4", "e7e5", "f2f4", "e5f4", "i1h3", "g7g5", "g1d4", "f7f6", "h3g5", "b8c6", "d4c3", "d7d5", "e4d5", "e8e1", "f1e1"),
            notation = "1. e4 e5 2. f4 e×f4 3. Nh3 g5 4. Bd4 f6 5. N×g5 Nc6 6. Bc3 d5 7. e×d5 Q×e1+ 8. K×e1",
            keyPly = 8,
            idea = "Если в Королевском гамбите чёрные упрямо держат пешку ходом 3... g5, белые наносят удар 4. Bd4! и на 4... f6 жертвуют коня 5. N×g5!!.",
            tactics = "Брать 5... f×g5?? смертельно из-за вскрытого разгрома по диагонали d4–h8! Чёрным приходится отдавать контригру через 6... d5 и размен ферзей."
        ),
        OpeningEntry(
            code = "C13",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Гамбит Фрома 10×8",
            subtitle = "1. f4 e5 2. f×e5 — разрушение фланга чёрных",
            evalLabel = "+0.55",
            movesUci = listOf("f2f4", "e7e5", "f4e5", "i8h6", "e2e4", "f7f6", "i1h3", "b8c6", "g1e3", "c6e5", "e3h6", "i7h6"),
            notation = "1. f4 e5 2. f×e5 Nh6 3. e4 f6 4. Nh3 Nc6 5. Be3 N×e5 6. B×h6 i×h6",
            keyPly = 10,
            idea = "Чёрные жертвуют пешку e5 ради темпов, но в Капабланке белые спокойно принимают вызов, защищают i2 (4. Nh3) и удерживают крепкий центр.",
            tactics = "Размен 6. B×h6! i×h6 наглухо разрушает пешечную структуру королевского фланга чёрных, оставляя сдвоенные слабости на линии h."
        ),
        OpeningEntry(
            code = "C14",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Принципиальный размен на i7",
            subtitle = "1. d4 d5 2. A×i7 Nh6 3. A×h8 R×h8",
            evalLabel = "+0.46",
            movesUci = listOf("d2d4", "d7d5", "c1i7", "i8h6", "i7h8", "j8h8", "i1h3", "f7f6", "f2f4", "h8i8", "c2c4", "c7c5"),
            notation = "1. d4 d5 2. A×i7 Nh6 3. A×h8 R×h8 4. Nh3 f6 5. f4 Ri8 6. c4 c5",
            keyPly = 5,
            idea = "Главный теоретический спор 10×8: белые отдают архиепископа за канцлера и пешку i7, затем укрепляются Nh3, f4 и c4. Лишняя пешка даёт стойкий перевес (+0.46).",
            tactics = "Чёрным обязательно бить 3... R×h8! и искать контригру по центру (f6, c5). Попытка скопировать удар ходом 3... A×i2?? проигрывает фигуру сразу (см. CT2)."
        ),
        OpeningEntry(
            code = "C15",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Скандинавская 10×8",
            subtitle = "1. e4 d5 2. e×d5 A×i2 — охота на Архиепископа",
            evalLabel = "+0.75",
            movesUci = listOf("e2e4", "d7d5", "e4d5", "c8i2", "i1h3", "c7c6", "c2c4", "i2h4", "j1i1", "h7h6", "i1i4", "h4j6"),
            notation = "1. e4 d5 2. e×d5 A×i2 3. Nh3 c6 4. c4 Ah4 5. Ri1 h6 6. Ri4 Aj6",
            keyPly = 8,
            idea = "Чёрные провоцируют 2. e×d5, чтобы ударить 2... A×i2. Белые спокойно прикрывают канцлера 3. Nh3! и строят сильный центр 4. c4.",
            tactics = "Фирменный лифт ладьи 5. Ri1! и 6. Ri4! прогоняет чёрного архиепископа на край доски (j6) с потерей 3 темпов — у белых подавляющее преимущество."
        ),
        OpeningEntry(
            code = "C16",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Двойной королевский прорыв",
            subtitle = "1. f4 f5 2. e4! Nh6 3. e×f5 N×f5 4. g4!",
            evalLabel = "+0.44",
            movesUci = listOf("f2f4", "f7f5", "e2e4", "i8h6", "e4f5", "h6f5", "g2g4", "g8d5", "i1g2", "d5g2", "f1g2", "h8g6"),
            notation = "1. f4 f5 2. e4 Nh6 3. e×f5 N×f5 4. g4 Bd5 5. Ng2 B×g2+ 6. K×g2 Cg6",
            keyPly = 6,
            idea = "Взрывная атака против симметричного 1. f4 f5: белые немедленно бьют 2. e4! и гонят коня с f5 ходом 4. g4!, вскрывая все линии на королевском фланге.",
            tactics = "Чёрные вынуждены разменивать слона на d5/g2 и подключать канцлера на g6; позиция носит дикий тактический характер с перевесом белых."
        ),
        OpeningEntry(
            code = "C17",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Атака h4 против Сицилианской",
            subtitle = "1. e4 c5 2. h4! Nc6 3. d3 h6 — штурм фланга",
            evalLabel = "+0.89",
            movesUci = listOf("e2e4", "c7c5", "h2h4", "b8c6", "d2d3", "h7h6", "i1h3", "d7d6", "f2f4", "g7g6", "g2g4", "i8g7"),
            notation = "1. e4 c5 2. h4 Nc6 3. d3 h6 4. Nh3 d6 5. f4 g6 6. g4 Ng7",
            keyPly = 4,
            idea = "Почему классическая Сицилианская слабее в 10×8: угроза d3+A×i7 вынуждает чёрных обороняться на королевском фланге (h6, g6, Ng7), пока белые безнаказанно катят лавину h4–f4–g4.",
            tactics = "У белых подавляющее пространство и простая атака на застрявшего в центре короля чёрных."
        ),
        OpeningEntry(
            code = "C18",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Латышский контргамбит 10×8",
            subtitle = "1. e4 f5 2. e×f5 h5 3. Nj3! — рейд коня на g6",
            evalLabel = "+0.87",
            movesUci = listOf("e2e4", "f7f5", "e4f5", "h7h5", "i1j3", "d7d6", "j3h4", "g8f7", "b1c3", "b8c6", "h4g6", "f7g6"),
            notation = "1. e4 f5 2. e×f5 h5 3. Nj3 d6 4. Nh4 Bf7 5. Nc3 Nc6 6. Ng6+ B×g6",
            keyPly = 6,
            idea = "Рискованный контргамбит 1... f5 наказывается холодным 2. e×f5 и нестандартным маршрутом коня 3. Ni1–j3–h4–g6+!, атакующим слабости королевского фланга.",
            tactics = "После 6. Ng6+ B×g6 7. f×g6 белые вскрывают вертикаль f и лишают чёрных безопасного укрытия для короля."
        ),
        OpeningEntry(
            code = "C19",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.SHARP,
            title = "Атака 2. h4 и выход Канцлера C×i3",
            subtitle = "1. e4 e5 2. h4 d6 3. Nh3 B×h4 ... 6. Bi3 B×i3 7. C×i3",
            evalLabel = "+0.02",
            movesUci = listOf("e2e4", "e7e5", "h2h4", "d7d6", "i1h3", "d8h4", "b1c3", "b8d7", "d2d3", "h7h6", "g1i3", "h4i3", "h1i3"),
            notation = "1. e4 e5 2. h4 d6 3. Nh3 B×h4 4. Nc3 Nd7 5. d3 h6 6. Bi3 B×i3 7. C×i3",
            keyPly = 11,
            idea = "Нестандартная фланговая жертва пешки уже на 2-м ходу! Белые сознательно отдают пешку h4, чтобы после 6. Bi3 B×i3 7. Ch1×i3 вывести канцлера на открытое пространство с 7-го хода.",
            tactics = "Канцлер на i3 мгновенно давит на центр и королевский фланг, полностью компенсируя отданную пешку."
        ),

        // ==================== CAPABLANCA: DEFENSE FOR BLACK (9) ====================
        OpeningEntry(
            code = "C20",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Симметричная стена за чёрных",
            subtitle = "1. d4 d5 2. Nh3 Nh6 3. c4 c5!",
            evalLabel = "+0.31",
            movesUci = listOf("d2d4", "d7d5", "i1h3", "i8h6", "c2c4", "c7c5", "c4d5", "c5d4", "d1b3", "a7a5"),
            notation = "1. d4 d5 2. Nh3 Nh6 3. c4 c5 4. c×d5 c×d4 5. Bb3 a5",
            keyPly = 5,
            idea = "Если белые уклоняются от 2. A×i7, чёрные немедленно защищают i7 ходом 2... Nh6 и наносят классический встречный удар 3... c5!, уравнивая шансы.",
            tactics = "После 4. c×d5 c×d4 и 5. Bb3 чёрные активно захватывают пространство на ферзевом фланге ходом 5... a5 и развивают фигуры без слабостей."
        ),
        OpeningEntry(
            code = "C21",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Контрудар d5 против атаки g4",
            subtitle = "Точная защита на 1. e4 e5 2. d3 Nh6 3. g4",
            evalLabel = "+0.55",
            movesUci = listOf("e2e4", "e7e5", "d2d3", "i8h6", "g2g4", "d7d5", "f2f3", "d5d4", "g1f2", "h6j5", "h2h3", "f7f6"),
            notation = "1. e4 e5 2. d3 Nh6 3. g4 d5 4. f3 d4 5. Bf2 Nj5 6. h3 f6",
            keyPly = 5,
            idea = "Правильная реакция чёрных на фланговый наскок 3. g4 — контрудар в центре 3... d5! с фиксацией пространства 4... d4 и переводом коня на j5.",
            tactics = "Главная опасность для чёрных — соблазниться на 3... N×g4??, что сразу проигрывает коня после 4. Bd1×g4! (см. ловушку CT3)."
        ),
        OpeningEntry(
            code = "C22",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Защита Коня против 1. d3",
            subtitle = "1. d3 Nh6! — активная альтернатива 1... h6",
            evalLabel = "+0.45",
            movesUci = listOf("d2d3", "i8h6", "e2e4", "d7d5", "g2g4", "d5e4", "d3e4", "f7f6", "f2f3", "c7c6"),
            notation = "1. d3 Nh6 2. e4 d5 3. g4 d×e4 4. d×e4 f6 5. f3 c6",
            keyPly = 3,
            idea = "Вместо пассивного 1... h6 чёрные прикрывают i7 развитием коня и сразу бьют по центру ходом 2... d5!, вскрывая вертикаль d.",
            tactics = "После 3. g4 d×e4 4. d×e4 чёрные укрепляют фланг ходом 4... f6 и получают прочную позицию с живой фигурной контригрой."
        ),
        OpeningEntry(
            code = "C23",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Голландская каменная стена",
            subtitle = "1. d4 f5 2. Nh3 Nh6 3. f4 d5 — крепкий щит",
            evalLabel = "+0.12",
            movesUci = listOf("d2d4", "f7f5", "i1h3", "i8h6", "f2f4", "d7d5", "b1d2", "b8d7", "e2e3", "h6f7"),
            notation = "1. d4 f5 2. Nh3 Nh6 3. f4 d5 4. Nd2 Nd7 5. e3 Nf7",
            keyPly = 5,
            idea = "Если на 1. d4 f5 белые не идут на острый размен A×i7, чёрные выстраивают «каменную стену» d5+f5 с надёжным переводом коня Nh6–f7.",
            tactics = "Кони чёрных прикрывают все ключевые поля e5/g5, а позиция близка к полному равенству (+0.12)."
        ),
        OpeningEntry(
            code = "C24",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Перехват против Английского (1. c4)",
            subtitle = "1. c4 d6! 2. h3 e5 3. d3 g5 — инициатива чёрных",
            evalLabel = "−0.14",
            movesUci = listOf("c2c4", "d7d6", "h2h3", "e7e5", "d2d3", "g7g5", "b1c3", "i8g7", "e2e4", "b8c6"),
            notation = "1. c4 d6 2. h3 e5 3. d3 g5 4. Nc3 Ng7 5. e4 Nc6",
            keyPly = 5,
            idea = "В 10×8 медленное 1. c4 позволяет чёрным немедленно создать угрозу A×i2 ходом 1... d6!, вынуждая 2. h3, и перехватить пространство на обоих флангах (e5, g5).",
            tactics = "Чёрные опережают белых в захвате пространства и получают комфортный перевес (−0.14) без малейшего риска."
        ),
        OpeningEntry(
            code = "C25",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Контргамбит Энглунда 10×8",
            subtitle = "1. d4 e5 2. d×e5 Nh6 — быстрая мобилизация",
            evalLabel = "+0.50",
            movesUci = listOf("d2d4", "e7e5", "d4e5", "i8h6", "b1c3", "d7d6", "e5d6", "c8d6", "h2h4", "b8c6"),
            notation = "1. d4 e5 2. d×e5 Nh6 3. Nc3 d6 4. e×d6 A×d6 5. h4 Nc6",
            keyPly = 7,
            idea = "Острый способ сбить белых с подготовки: чёрные отдают пешку e5, защищают i7 ходом 2... Nh6 и выводят архиепископа на активное поле 4... A×d6!",
            tactics = "Архиепископ на d6 стреляет прямо в королевский фланг белых, заставляя белых играть точно (5. h4)."
        ),
        OpeningEntry(
            code = "C26",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Опровержение Гроба 1. g4 ходом 1... h5!",
            subtitle = "1. g4 h5! — активация чёрного Канцлера",
            evalLabel = "−0.15",
            movesUci = listOf("g2g4", "h7h5", "g4h5", "e7e5", "h2h3", "h8h5", "e2e4", "h5h7", "d2d3", "f7f5"),
            notation = "1. g4 h5 2. g×h5 e5 3. h3 C×h5 4. e4 Ch7 5. d3 f5",
            keyPly = 2,
            idea = "На агрессивное 1. g4 лучший и самый жёсткий ответ чёрных — немедленный подрыв 1... h5!. Чёрные вскрывают линию h для своего канцлера и захватывают центр e5+f5.",
            tactics = "После 2. g×h5 e5 3. h3 C×h5 чёрные полностью перехватывают инициативу (−0.15) при разрушенном фланге белых."
        ),
        OpeningEntry(
            code = "C27",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Крепость f5 против 1. h3",
            subtitle = "1. h3 f5! 2. d3 Nh6 — полное уравнение",
            evalLabel = "−0.01",
            movesUci = listOf("h2h3", "f7f5", "d2d3", "i8h6", "b1d2", "e7e5", "e2e4", "b8c6", "g2g3", "d7d5"),
            notation = "1. h3 f5 2. d3 Nh6 3. Nd2 e5 4. e4 Nc6 5. g3 d5",
            keyPly = 2,
            idea = "На тихое 1. h3 чёрные смело захватывают центр ходом 1... f5!, прикрывают i7 (2... Nh6) и строят идеальный пешечный треугольник d5–e5–f5.",
            tactics = "Позиция абсолютно равна (−0.01), а у чёрных более свободное развитие фигур в центре."
        ),
        OpeningEntry(
            code = "C28",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.DEFENSE,
            title = "Французская 10×8 (осторожно!)",
            subtitle = "1. e4 e6 2. d4 h6 3. f4 d5 4. e5 — почему трудно",
            evalLabel = "+0.91",
            movesUci = listOf("e2e4", "e7e6", "d2d4", "h7h6", "f2f4", "d7d5", "e4e5", "f7f6", "g1f2", "c7c5"),
            notation = "1. e4 e6 2. d4 h6 3. f4 d5 4. e5 f6 5. Bf2 c5",
            keyPly = 4,
            idea = "Урок теории 10×8: классическая Французская 1... e6 работает хуже, чем в 8×8, потому что после 2. d4 чёрные вынуждены терять темп на 2... h6 против A×i7.",
            tactics = "Белые успевают выстроить гигантский клин d4–e5–f4 (+0.91); единственный шанс чёрных — немедленный двойной подрыв f6 и c5."
        ),

        // ==================== CAPABLANCA: TRAPS & BLUNDERS (10) ====================
        OpeningEntry(
            code = "CT1",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Зевок g6?? и прыжок Канцлера Ci3!!",
            subtitle = "1. d3 g6?? 2. A×i7! Ci6 3. Ci3!!",
            evalLabel = "+2.58",
            movesUci = listOf("d2d3", "g7g6", "c1i7", "h8i6", "h1i3", "i6i7", "i3i7", "e7e6", "h2h4", "d8f6"),
            notation = "1. d3 g6 2. A×i7 Ci6 3. Ci3 C×i7 4. C×i7 e6 5. h4 Bf6",
            keyPly = 4,
            idea = "После 1. d3 единственный чистый способ перекрыть диагональ c1–i7 — это 1... h6!. Ход 1... g6?? оставляет поле i7 без защиты.",
            tactics = "На 2. A×i7! чёрные пытаются отбиться ходом 2... Ci6, но наталкиваются на тактический удар 3. Ch1–i3!!: белый канцлер защищает архиепископа и на 3... C×i7 забирает 4. C×i7! с решающим перевесом."
        ),
        OpeningEntry(
            code = "CT2",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Ловушка зеркального A×i2??",
            subtitle = "1. d4 d5 2. A×i7 Nh6 3. A×h8 A×i2?? 4. Ci3!",
            evalLabel = "+5.45",
            movesUci = listOf("d2d4", "d7d5", "c1i7", "i8h6", "i7h8", "c8i2", "h1i3", "i2f5", "h8j6", "e7e5"),
            notation = "1. d4 d5 2. A×i7 Nh6 3. A×h8 A×i2 4. Ci3 Af5 5. Aj6 e5",
            keyPly = 6,
            idea = "Классическая ошибка жадности: вместо обязательного 3... R×h8! чёрные пытаются «отзеркалить» взятие ходом 3... A×i2??.",
            tactics = "Белые спасают канцлера прыжком 4. Ch1–i3!, а затем спокойно уводят своего архиепископа с h8 на j6 — белые остаются с чистой лишней фигурой!"
        ),
        OpeningEntry(
            code = "CT3",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Снайпер Bd1×g4! (привычка из 8×8)",
            subtitle = "1. e4 e5 2. d3 Nh6 3. g4 N×g4?? 4. B×g4!",
            evalLabel = "+2.88",
            movesUci = listOf("e2e4", "e7e5", "d2d3", "i8h6", "g2g4", "h6g4", "d1g4", "h7h6", "i1g2", "b8c6"),
            notation = "1. e4 e5 2. d3 Nh6 3. g4 N×g4 4. B×g4 h6 5. Ng2 Nc6",
            keyPly = 6,
            idea = "Ловушка мышечной памяти из классических шахмат: игроки часто забывают, что в Капабланке на d1 стоит слон, а не ферзь.",
            tactics = "Ход 2. d3 уже открыл диагональ d1–g4. Попытка забрать «висящую» пешку 3... N×g4?? стоит чёрным целого коня после 4. Bd1×g4!."
        ),
        OpeningEntry(
            code = "CT4",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Снайпер Bd1×i6! против Канцлера",
            subtitle = "1. e4 Ci6?? 2. B×i6! j×i6 (82% в архиве)",
            evalLabel = "+6.00",
            movesUci = listOf("e2e4", "h8i6", "d1i6", "j7i6", "d2d3", "i8h6", "f2f3", "b8c6"),
            notation = "1. e4 Ci6 2. B×i6 j×i6 3. d3 Nh6 4. f3 Nc6",
            keyPly = 2,
            idea = "Главная заповедь дебюта 10×8: не выпрыгивать составными фигурами на 6-ю горизонталь без расчёта открытых диагоналей слонов.",
            tactics = "После 1. e4 (как и 1. e3) открывается диагональ d1–i6. Беспечное 1... Ci6?? мгновенно проигрывает канцлера за слона — 2. Bd1×i6! j×i6."
        ),
        OpeningEntry(
            code = "CT5",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Зеркальный снайпер Bg1×b6!",
            subtitle = "1. f4 Ab6?? 2. B×b6! a×b6",
            evalLabel = "+6.29",
            movesUci = listOf("f2f4", "c8b6", "g1b6", "a7b6", "d2d4", "e7e5", "f4e5", "i8h6"),
            notation = "1. f4 Ab6 2. B×b6 a×b6 3. d4 e5 4. f×e5 Nh6",
            keyPly = 2,
            idea = "Точная симметрия ловушки CT4 на другом фланге: ход 1. f4 (или 1. f3) сразу открывает дальнобойного слона g1 на b6.",
            tactics = "Выпад 1... Ab6?? проигрывает архиепископа за слона на 2-м ходу после 2. Bg1×b6! a×b6, оставляя чёрных с разбитым ферзевым флангом."
        ),
        OpeningEntry(
            code = "CT6",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Зевок g6?? в 1. e4 e5 2. d3",
            subtitle = "1. e4 e5 2. d3 g6?? 3. A×i7! Ng7 4. Qd2",
            evalLabel = "+2.82",
            movesUci = listOf("e2e4", "e7e5", "d2d3", "g7g6", "c1i7", "i8g7", "e1d2", "g6g5", "i7h8", "j8h8"),
            notation = "1. e4 e5 2. d3 g6 3. A×i7 Ng7 4. Qd2 g5 5. A×h8 R×h8",
            keyPly = 4,
            idea = "После 1. e4 e5 2. d3 белые угрожают A×i7, а чёрные ошибочно пытаются фианкеттировать коня через 2... g6??.",
            tactics = "В отличие от 1. d3 g6, здесь после 3. A×i7 Ng7 ферзь белых сразу выходит на d2 (4. Qd2!), отбирая контригру и оставляя белых с лишней пешкой и разгромной атакой (+2.82)."
        ),
        OpeningEntry(
            code = "CT7",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Промежуточное 4. h3! против d6??",
            subtitle = "1. e4 e5 2. d3 d6?? 3. A×i7! Nh6 4. h3!",
            evalLabel = "+1.09",
            movesUci = listOf("e2e4", "e7e5", "d2d3", "d7d6", "c1i7", "i8h6", "h2h3", "f7f5", "i7h8", "j8h8"),
            notation = "1. e4 e5 2. d3 d6 3. A×i7 Nh6 4. h3 f5 5. A×h8 R×h8",
            keyPly = 6,
            idea = "Тонкая тактика промежуточного хода: на 2... d6?? чёрные рассчитывают на встречный удар Ac8×i2 после 3. A×i7.",
            tactics = "Вместо поспешного 4. A×h8 белые вставляют хладнокровное 4. h3!! — наглухо перекрывают диагональ чёрному архиепископу и спокойно забирают канцлера ходом позже (+1.09)."
        ),
        OpeningEntry(
            code = "CT8",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Преждевременное 2... f5? без h6",
            subtitle = "1. e4 e5 2. d3 f5? 3. e×f5! — дыра в центре",
            evalLabel = "+1.21",
            movesUci = listOf("e2e4", "e7e5", "d2d3", "f7f5", "e4f5", "h7h6", "f2f4", "d7d6", "b1c3", "c8f5"),
            notation = "1. e4 e5 2. d3 f5 3. e×f5 h6 4. f4 d6 5. Nc3 A×f5",
            keyPly = 4,
            idea = "Попытка чёрных игнорировать угрозу A×i7 острым контрударом 2... f5? натыкается на точное 3. e×f5!.",
            tactics = "Чёрным всё равно приходится тратить темп на 3... h6, после чего белые бьют 4. f4! и захватывают полный контроль над центром (+1.21)."
        ),
        OpeningEntry(
            code = "CT9",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Антидебют: прыжок 1. Ab3??",
            subtitle = "Почему ранний вылет Архиепископа стоит пешку",
            evalLabel = "−0.91",
            movesUci = listOf("c1b3", "f7f5", "c2c4", "e7e5", "b1c3", "b8c6", "d2d3", "g7g5", "b3d2", "h7h6"),
            notation = "1. Ab3 f5 2. c4 e5 3. Nc3 Nc6 4. d3 g5 5. Ad2 h6",
            keyPly = 2,
            idea = "Худший фигурный первый ход в архиве (46.8% за белых): архиепископ на b3 ничего не атакует, мешает пешке b и теряет темпы.",
            tactics = "Чёрные спокойно захватывают весь центр ходами 1... f5!, 2... e5! и 4... g5!, вынуждая архиепископа позорно отступать на d2 (−0.91)."
        ),
        OpeningEntry(
            code = "CT10",
            variant = Variant.CAPABLANCA,
            category = TheoryCategory.TRAP,
            title = "Антидебют: 1. i3?? — худший ход в игре",
            subtitle = "1. i3?? f5! — самоослабление фланга",
            evalLabel = "−0.63",
            movesUci = listOf("i2i3", "f7f5", "h2h4", "i8h6", "i1h3", "e7e5", "d2d4", "d7d6", "b1d2", "e5e4"),
            notation = "1. i3 f5 2. h4 Nh6 3. Nh3 e5 4. d4 d6 5. Nd2 e4",
            keyPly = 2,
            idea = "Новички иногда играют 1. i3, пытаясь «спрятать» незащищённую пешку i2. На деле это худший пешечный первый ход игры.",
            tactics = "1. i3 не развивает фигур, отбирает поле i3 у канцлера и отдаёт чёрным инициативу после 1... f5! и 3... e5! (−0.63). Правильная защита i2 — это 1. Nh3 или 1. h3."
        ),

        // ==================== GOTHIC: MAIN (5) ====================
        OpeningEntry(
            code = "G01",
            variant = Variant.GOTHIC,
            category = TheoryCategory.MAIN,
            title = "Готический фианкетто Канцлера",
            subtitle = "1. g4 g5 2. Cg2!! — главный хит Готики",
            evalLabel = "+0.25",
            movesUci = listOf("g2g4", "g7g5", "e1g2", "d7d6", "b1c3", "b8c6", "d2d3", "h7h6", "h2h4", "g5h4", "i1j3", "c6e5"),
            notation = "1. g4 g5 2. Cg2 d6 3. Nc3 Nc6 4. d3 h6 5. h4 g×h4 6. Nj3 Ne5",
            keyPly = 2,
            idea = "В Готике все 10 пешек защищены со старта, а канцлер стоит на e1. Ход 1. g4 освобождает поле g2 для уникального прыжка 2. Ce1–g2!!, откуда канцлер держит вертикаль g, 2-ю горизонталь и центр.",
            tactics = "Борьба сразу разгорается вокруг фланга g–h: подрыв 5. h4! вскрывает линии для белых фигур, а конь с i1 переводится на j3 с давлением на h4/i5."
        ),
        OpeningEntry(
            code = "G02",
            variant = Variant.GOTHIC,
            category = TheoryCategory.MAIN,
            title = "Фианкетто Слона и батарея g1–g2",
            subtitle = "1. Nc3 d6 2. d4 h5 3. g3 Nh6 4. Bg2",
            evalLabel = "+0.25",
            movesUci = listOf("b1c3", "d7d6", "d2d4", "h7h5", "g2g3", "i8h6", "h1g2", "g7g6", "h2h4", "h8g7", "i1h3", "b8c6"),
            notation = "1. Nc3 d6 2. d4 h5 3. g3 Nh6 4. Bg2 g6 5. h4 Bg7 6. Nh3 Nc6",
            keyPly = 6,
            idea = "Классическая позиционная схема Готики без ослаблений: 3. g3 и 4. Bh1–g2 выстраивают мощную батарею со стоящим на g1 архиепископом, пока Nc3 и d4 контролируют центр.",
            tactics = "В ответ на 2... h5 белые фиксируют фланг ходом 5. h4 и гармонично завершают развитие 6. Nh3, оставляя свободу выбора стороны рокировки."
        ),
        OpeningEntry(
            code = "G03",
            variant = Variant.GOTHIC,
            category = TheoryCategory.MAIN,
            title = "Центральный дебют Готики",
            subtitle = "1. e4 e5 2. d3 g5 3. g4 с переводом Cg2",
            evalLabel = "+0.35",
            movesUci = listOf("e2e4", "e7e5", "d2d3", "g7g5", "g2g4", "d7d6", "e1g2", "h7h6", "b1c3", "b8c6", "h2h4", "h8f6"),
            notation = "1. e4 e5 2. d3 g5 3. g4 d6 4. Cg2 h6 5. Nc3 Nc6 6. h4 Bf6",
            keyPly = 6,
            idea = "Даже при классическом начале 1. e4 e5 центр тяжести в Готике быстро смещается к борьбе за вертикаль g и переводу канцлера 4. Ce1–g2.",
            tactics = "Белые готовят прорыв 6. h4! против пешки g5; чёрным важно вовремя активизировать слона 6... Bf6 для защиты фланга."
        ),
        OpeningEntry(
            code = "G04",
            variant = Variant.GOTHIC,
            category = TheoryCategory.MAIN,
            title = "Фланговый зажим 1. h3 + f4",
            subtitle = "1. h3 g5 2. Nc3 Nc6 3. g4 ... 5. f4 g×f4 6. B×f4",
            evalLabel = "+0.22",
            movesUci = listOf("h2h3", "g7g5", "b1c3", "b8c6", "g2g4", "d7d6", "d2d3", "h7h6", "f2f4", "g5f4", "c1f4"),
            notation = "1. h3 g5 2. Nc3 Nc6 3. g4 d6 4. d3 h6 5. f4 g×f4 6. B×f4",
            keyPly = 8,
            idea = "Надёжный позиционный старт 1. h3 (или 1. d3): белые подготавливают g4 и затем подрывают фланг ходом 5. f4!, выводя слона c1 прямо на активное поле f4.",
            tactics = "Открытая диагональ c1–h6 и полуоткрытая линия f дают белым устойчивое давление без ослабления короля."
        ),
        OpeningEntry(
            code = "G05",
            variant = Variant.GOTHIC,
            category = TheoryCategory.MAIN,
            title = "Захват центра d4–d5 в Готике",
            subtitle = "1. d4 h5 2. g3 Nh6 3. Nc3 g6 4. d5!",
            evalLabel = "+0.17",
            movesUci = listOf("d2d4", "h7h5", "g2g3", "i8h6", "b1c3", "g7g6", "d4d5", "d7d6", "h2h4", "h8g7"),
            notation = "1. d4 h5 2. g3 Nh6 3. Nc3 g6 4. d5 d6 5. h4 Bg7",
            keyPly = 6,
            idea = "Белые занимают центр 1. d4 и на фланговую игру чёрных (1... h5) клином 4. d5! разрезают доску пополам, стесняя развитие ферзевого фланга чёрных.",
            tactics = "После 5. h4 белые пресекают движение h-пешки и получают прочное пространственное преимущество."
        ),

        // ==================== GOTHIC: ATTACK & GAMBITS (4) ====================
        OpeningEntry(
            code = "G10",
            variant = Variant.GOTHIC,
            category = TheoryCategory.SHARP,
            title = "Острый центр d4–d5 и размен B×d4",
            subtitle = "1. d4 d5 2. Nh3 Nc6 3. Nc3 g6 4. g3 B×d4!",
            evalLabel = "+0.17",
            movesUci = listOf("d2d4", "d7d5", "i1h3", "b8c6", "b1c3", "g7g6", "g2g3", "h8d4", "c3d5", "i8h6", "c2c3", "d4g7"),
            notation = "1. d4 d5 2. Nh3 Nc6 3. Nc3 g6 4. g3 B×d4 5. N×d5 Nh6 6. c3 Bg7",
            keyPly = 7,
            idea = "Быстрое фигурное давление на центр: на 4. g3 чёрные смело забирают центральную пешку 4... Bh8×d4!, на что белые отвечают встречным 5. N×d5.",
            tactics = "Позиция вскрывается с первых ходов: белые подкрепляют центр ходом 6. c3, оттесняя слона на g7, при полном динамическом равновесии."
        ),
        OpeningEntry(
            code = "G11",
            variant = Variant.GOTHIC,
            category = TheoryCategory.SHARP,
            title = "Готическая Скандинавская с 2. g4!",
            subtitle = "1. e4 d5 2. g4! d×e4 3. Nc3 Nh6 4. h3 f5",
            evalLabel = "+0.50",
            movesUci = listOf("e2e4", "d7d5", "g2g4", "d5e4", "b1c3", "i8h6", "h2h3", "f7f5", "g4f5", "h6f5", "c3e4", "g7g6"),
            notation = "1. e4 d5 2. g4 d×e4 3. Nc3 Nh6 4. h3 f5 5. g×f5 N×f5 6. N×e4 g6",
            keyPly = 2,
            idea = "В Готике на 1. e4 d5 сильнее всего не бить сразу d5, а бросить фланговый гамбит 2. g4!!, быстро отыгрывая пешку на e4 с перевесом в развитии.",
            tactics = "После 5. g×f5 N×f5 6. N×e4 конь белых доминирует в центре, а королевский фланг чёрных ослаблен."
        ),
        OpeningEntry(
            code = "G12",
            variant = Variant.GOTHIC,
            category = TheoryCategory.SHARP,
            title = "Вторжение Канцлера C×g5!",
            subtitle = "1. g4 g5 2. Cg2 h5? 3. g×h5! ... 6. B×g5 B×g5 7. C×g5",
            evalLabel = "+0.77",
            movesUci = listOf("g2g4", "g7g5", "e1g2", "h7h5", "g4h5", "i8h6", "d2d3", "b8c6", "b1c3", "h8f6", "c1g5", "f6g5", "g2g5"),
            notation = "1. g4 g5 2. Cg2 h5 3. g×h5 Nh6 4. d3 Nc6 5. Nc3 Bf6 6. B×g5 B×g5 7. C×g5",
            keyPly = 10,
            idea = "Наказание за поспешный фланговый подрыв 2... h5? в главном варианте Готики: белые бьют 3. g×h5! и готовят вскрытие линии g.",
            tactics = "Тактический финал 6. B×g5! B×g5 7. C×g5! — белый канцлер с g2 врывается прямо на 5-ю горизонталь с огромной атакой (+0.77)."
        ),
        OpeningEntry(
            code = "G13",
            variant = Variant.GOTHIC,
            category = TheoryCategory.SHARP,
            title = "Разгром Сицилианской в Готике",
            subtitle = "1. e4 c5 2. g4! h6 3. d3 g5 4. h4 — атака фланга",
            evalLabel = "+0.63",
            movesUci = listOf("e2e4", "c7c5", "g2g4", "h7h6", "d2d3", "g7g5", "h2h4", "d7d6", "b1c3", "g8j5"),
            notation = "1. e4 c5 2. g4 h6 3. d3 g5 4. h4 d6 5. Nc3 Aj5+",
            keyPly = 4,
            idea = "Ход 1... c5 оставляет без внимания королевский фланг, где в Готике сосредоточена главная ударная мощь (g1/h1). Белые немедленно атакуют g4 + h4!",
            tactics = "Чёрным приходится искать контригру резким шахом архиепископа 5... Aj5+, но белые сохраняют сильную инициативу (+0.63)."
        ),

        // ==================== GOTHIC: DEFENSE FOR BLACK (3) ====================
        OpeningEntry(
            code = "G20",
            variant = Variant.GOTHIC,
            category = TheoryCategory.DEFENSE,
            title = "Гамбит Фрома в Готике (за чёрных)",
            subtitle = "1. f4 e5! — почему 1. f4 слабее в Готике",
            evalLabel = "−0.09",
            movesUci = listOf("f2f4", "e7e5", "f4e5", "d7d6", "e5d6", "c7d6", "d2d4", "b8c6", "i1h3", "g7g6"),
            notation = "1. f4 e5 2. f×e5 d6 3. e×d6 c×d6 4. d4 Nc6 5. Nh3 g6",
            keyPly = 3,
            idea = "Главный контраст с Капабланкой: в Готике 1. f4 ослабляет центр перед канцлером e1. Жертва 1... e5! 2. f×e5 d6 3. e×d6 c×d6 мгновенно открывает ферзя d8, слона c8 и канцлера e8.",
            tactics = "Чёрные перехватывают инициативу уже к 5-му ходу и получают комфортную атаку без всякой компенсации у белых."
        ),
        OpeningEntry(
            code = "G21",
            variant = Variant.GOTHIC,
            category = TheoryCategory.DEFENSE,
            title = "Контратака h5 против Английского",
            subtitle = "1. c4 e5 2. g4 g5 3. Nc3 h5! — вскрытие линии h",
            evalLabel = "+0.05",
            movesUci = listOf("c2c4", "e7e5", "g2g4", "g7g5", "b1c3", "h7h5", "d2d3", "h5g4", "h2h3", "g4h3", "i1h3", "g5g4"),
            notation = "1. c4 e5 2. g4 g5 3. Nc3 h5 4. d3 h×g4 5. h3 g×h3 6. N×h3 g4",
            keyPly = 5,
            idea = "Если белые медлят ходом 1. c4, чёрные смело занимают центр 1... e5, останавливают белых на 2... g5 и сами взрывают фланг ходом 3... h5!.",
            tactics = "После вскрытия линии h чёрные толкают 6... g4!, отбрасывая коня и полностью уравнивая игру."
        ),
        OpeningEntry(
            code = "G22",
            variant = Variant.GOTHIC,
            category = TheoryCategory.DEFENSE,
            title = "Симметрия 1. f4 f5 в Готике",
            subtitle = "1. f4 f5 2. Nh3 Nh6 3. g3 g6 — надёжное равенство",
            evalLabel = "+0.20",
            movesUci = listOf("f2f4", "f7f5", "i1h3", "i8h6", "g2g3", "g7g6", "b1c3", "b8c6", "h3g5", "d7d6"),
            notation = "1. f4 f5 2. Nh3 Nh6 3. g3 g6 4. Nc3 Nc6 5. Ng5 d6",
            keyPly = 8,
            idea = "Спокойный, плотный ответ на 1. f4 для тех, кто не хочет гамбита 1... e5: симметричное развитие Nh6, g6, Nc6 надёжно держит центр.",
            tactics = "На выпад 5. Ng5 чёрные спокойно укрепляют центр 5... d6 и отвечают встречным прыжком Nh6–g4."
        ),

        // ==================== GOTHIC: TRAPS & BLUNDERS (4) ====================
        OpeningEntry(
            code = "GT1",
            variant = Variant.GOTHIC,
            category = TheoryCategory.TRAP,
            title = "Ловушка подрыва 2... f5??",
            subtitle = "1. e4 e5 2. g4 f5?? 3. e×f5!",
            evalLabel = "+2.25",
            movesUci = listOf("e2e4", "e7e5", "g2g4", "f7f5", "e4f5", "i8h6", "b1c3", "c7c6", "i1h3", "d7d5"),
            notation = "1. e4 e5 2. g4 f5 3. e×f5 Nh6 4. Nc3 c6 5. Nh3 d5",
            keyPly = 4,
            idea = "Попытка чёрных резко взорвать фланг ходом 2... f5?? оголяет короля на f8, когда у белых в центре уже заряжены канцлер e1 и архиепископ g1.",
            tactics = "После 3. e×f5! пешку f5 тяжело отыграть без новых ослаблений, а белые с темпами выводят коней и захватывают решающий перевес (+2.25)."
        ),
        OpeningEntry(
            code = "GT2",
            variant = Variant.GOTHIC,
            category = TheoryCategory.TRAP,
            title = "Крах Королевского гамбита в Готике!",
            subtitle = "1. e4 e5 2. f4?? e×f4! — контраст с Капабланкой",
            evalLabel = "−1.12",
            movesUci = listOf("e2e4", "e7e5", "f2f4", "e5f4", "d2d4", "i8h6", "i1h3", "g7g5", "g2g3", "b8c6"),
            notation = "1. e4 e5 2. f4 e×f4 3. d4 Nh6 4. Nh3 g5 5. g3 Nc6",
            keyPly = 3,
            idea = "Ловушка привычки из Капабланки: там 1. e4 e5 2. f4 — отличный равный гамбит (C11), а в Готике 2. f4?? — серьёзный зевок!",
            tactics = "В Готике на h1 стоит слон (а не канцлер!), поэтому белые не могут ни защитить короля прыжком Cf2, ни остановить ...g5. Чёрные забирают пешку с перевесом −1.12."
        ),
        OpeningEntry(
            code = "GT3",
            variant = Variant.GOTHIC,
            category = TheoryCategory.TRAP,
            title = "Ранняя вылазка Канцлера 1... Cd6?",
            subtitle = "1. e4 Cd6? 2. f4! h5 3. d4 g6 4. e5 Ce8",
            evalLabel = "+0.92",
            movesUci = listOf("e2e4", "e8d6", "f2f4", "h7h5", "d2d4", "g7g6", "e4e5", "d6e8", "g2g3", "i8h6"),
            notation = "1. e4 Cd6 2. f4 h5 3. d4 g6 4. e5 Ce8 5. g3 Nh6",
            keyPly = 2,
            idea = "В Готике соблазнительно выпрыгнуть центральным канцлером на 1-м ходу, но он немедленно становится мишенью для пешечного катка.",
            tactics = "Ходы 2. f4!, 3. d4! и 4. e5! с темпами отбрасывают канцлера обратно на e8, отдавая белым идеальный пешечный центр и перевес в развитии."
        ),
        OpeningEntry(
            code = "GT4",
            variant = Variant.GOTHIC,
            category = TheoryCategory.TRAP,
            title = "Фланговый подрыв 1. g4 f5?",
            subtitle = "1. g4 f5? 2. g×f5! — вскрытие диагонали h1–d5",
            evalLabel = "+0.99",
            movesUci = listOf("g2g4", "f7f5", "g4f5", "i8h6", "d2d3", "d7d5", "i1h3", "h6f5", "b1c3", "h7h6"),
            notation = "1. g4 f5 2. g×f5 Nh6 3. d3 d5 4. Nh3 N×f5 5. Nc3 h6",
            keyPly = 2,
            idea = "В ответ на 1. g4 надёжно играть 1... g5! (см. G01). Необдуманное 1... f5? ослабляет диагональ h1–d5 и оставляет чёрных без защиты фланга.",
            tactics = "После 2. g×f5! белые спокойно развиваются (d3, Nh3, Nc3) и готовят неприятный удар слоном Bh1–d5! с крупным позиционным перевесом."
        )
    )

    fun entriesFor(variant: Variant, category: TheoryCategory = TheoryCategory.ALL): List<OpeningEntry> {
        return entries.filter { e ->
            e.variant == variant && (category == TheoryCategory.ALL || e.category == category)
        }
    }

    fun detectOpening(variant: Variant, playedUci: List<String>): OpeningEntry? {
        if (playedUci.size < 2) return null
        var best: OpeningEntry? = null
        var bestLen = 1
        for (e in entries) {
            if (e.variant != variant) continue
            val maxCheck = minOf(playedUci.size, e.movesUci.size)
            var matched = 0
            while (matched < maxCheck && playedUci[matched] == e.movesUci[matched]) {
                matched++
            }
            if (matched >= 2 && matched > bestLen) {
                bestLen = matched
                best = e
            }
        }
        return best
    }
}
