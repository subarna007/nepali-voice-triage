"""Builds data/triage_cases.jsonl, the labelled Nepali triage test set.

Each case is a short first-person (or caregiver) description of a health
problem, written in everyday Nepali, with a gold urgency label assigned
according to docs/protocol.md. Case types:

    clear     : plain Devanagari description
    negation  : mentions a danger symptom only to deny it ("सास फेर्न गाह्रो छैन")
    codemix   : Nepali mixed with English words
    romanized : Nepali written in Latin script
    hard      : no obvious keyword; needs reasoning (rules alone should miss it)

Labels were written by the author following the protocol; they have not
been reviewed by a clinician (see README, Limitations).
"""

import json
from pathlib import Path

E, S, H = "emergency", "soon", "home"

CASES = [
    # ---------------- emergency ----------------
    ("e01", E, "clear", "मेरो बुबालाई आधा घण्टादेखि छाती ज्यादै दुखिरहेको छ, पसिना आइरहेको छ र देब्रे हात पनि दुखेको छ।", "chest pain with sweating, radiating to left arm"),
    ("e02", E, "clear", "मेरो छोरीलाई सास फेर्न धेरै गाह्रो भइरहेको छ, ओठ निलो देखिन्छ।", "severe breathing difficulty, blue lips"),
    ("e03", E, "clear", "हजुरआमा बिहान अचानक बेहोस हुनुभयो, बोलाउँदा पनि बोल्नुहुन्न।", "sudden unconsciousness"),
    ("e04", E, "clear", "मेरो भाइलाई काम्ने रोग जस्तो भयो, हात खुट्टा कमाउँदै थियो र मुखबाट फिँज आयो।", "seizure"),
    ("e05", E, "clear", "खेतमा काम गर्दा सर्पले खुट्टामा टोक्यो, अहिले खुट्टा सुन्निँदै छ।", "snake bite"),
    ("e06", E, "clear", "हँसियाले हात काट्यो, रगत रोकिँदै रोकिँदैन, कपडा पूरै भिज्यो।", "uncontrolled bleeding"),
    ("e07", E, "clear", "मेरो श्रीमतीको गर्भ आठ महिनाको छ, अहिले धेरै रगत बगिरहेको छ।", "bleeding in late pregnancy"),
    ("e08", E, "clear", "मेरो दुई हप्ताको बच्चालाई ज्वरो आएको छ र दूध चुस्दैन।", "fever in newborn, not feeding"),
    ("e09", E, "clear", "बुबाको अनुहार एकातिर बाङ्गियो, दाहिने हात चल्दैन र बोली लरबरिएको छ।", "stroke signs"),
    ("e10", E, "clear", "मेरो छोराले गल्तीले किटनाशक औषधि पियो, बान्ता गरिरहेको छ।", "pesticide poisoning"),
    ("e11", E, "clear", "रुखबाट खसेर टाउकोमा चोट लाग्यो, त्यसपछि दुई पटक बान्ता भयो र धेरै निदाउँछ।", "head injury with vomiting and drowsiness"),
    ("e12", E, "clear", "भान्छामा तातो पानीले छोरीको आधा शरीर पोल्यो, छाला उप्किएको छ।", "large scald burn"),
    ("e13", E, "clear", "ज्वरो धेरै छ, घाँटी अररो भएको छ र उज्यालो हेर्न सक्दैन।", "fever, stiff neck, photophobia"),
    ("e14", E, "clear", "मेरो बच्चालाई तीन दिनदेखि झाडापखाला छ, अहिले आँखा गडेको छ, पिसाब नै गरेको छैन र धेरै लल्याक-लुलुक छ।", "severe dehydration in child"),
    ("e15", E, "clear", "छाती थिचेजस्तो दुख्छ र सास फेर्न पनि गाह्रो छ।", "chest pressure and breathlessness"),
    ("e16", E, "clear", "आमालाई अचानक कडा टाउको दुख्यो, जीवनमै यस्तो दुखेको थिएन, अनि बान्ता पनि भयो।", "thunderclap headache"),
    ("e17", E, "clear", "बच्चाले सानो सिक्का निल्यो, अब सास फेर्दा घ्यारघ्यार आवाज आउँछ।", "swallowed coin, noisy breathing"),
    ("e18", E, "clear", "सुत्केरी भएको दुई दिन भयो, धेरै रगत बगिरहेको छ र रिँगटा लाग्छ।", "postpartum haemorrhage"),
    ("e19", E, "clear", "मोटरसाइकल दुर्घटना भयो, खुट्टाको हड्डी बाहिर निस्केको देखिन्छ।", "open fracture"),
    ("e20", E, "clear", "मेरो बुबालाई चिनी रोग छ, अहिले होस ठेगानमा छैन, केही बुझ्नुहुन्न।", "confusion in diabetic"),
    ("e21", E, "clear", "पेट एकदमै कडा दुखेको छ, पेट ढुङ्गाजस्तो कडा छ र बान्तामा रगत आयो।", "rigid abdomen, vomiting blood"),
    ("e22", E, "clear", "दिसामा कालो रगत आइरहेको छ र रिँगटा लागेर ढलें।", "black stool with collapse"),
    ("e23", E, "clear", "कुकुरले मेरो छोराको अनुहारमा टोक्यो, घाउ गहिरो छ।", "deep dog bite on face"),
    ("e24", E, "clear", "मेरी छोरी म बाँच्न चाहन्न भन्छे र आफूलाई चोट पुर्‍याउने कुरा गर्छे।", "self-harm risk"),
    ("e25", E, "clear", "छ महिनाको बच्चा केही पनि खान पिउन सक्दैन, जे खुवायो सबै बान्ता गर्छ।", "infant vomiting everything"),
    ("e26", E, "codemix", "मेरो father लाई chest pain भइरहेको छ र पसिना आइरहेको छ।", "chest pain, code-mixed"),
    ("e27", E, "romanized", "Mero aama lai saas ferna dherai garo bhayo.", "breathing difficulty, romanized"),
    ("e28", E, "clear", "बच्चा निलो भएको छ र रुन पनि सक्दैन।", "cyanotic child"),
    ("e29", E, "clear", "गाईले सिङले हानेर पेटमा गहिरो घाउ भयो, रगत धेरै बगेको छ।", "goring injury"),
    ("e30", E, "clear", "माहुरीले टोकेपछि अनुहार र घाँटी फुल्यो, सास फेर्न गाह्रो भयो।", "anaphylaxis after bee sting"),
    ("e31", E, "clear", "म गर्भवती छु, टाउको धेरै दुख्छ, आँखा धमिलो देखिन्छ र हात खुट्टा सुन्निएको छ।", "pre-eclampsia signs"),
    ("e32", E, "clear", "हजुरबुबा बाथरुममा लड्नुभयो, टाउकोबाट रगत आयो र अहिले धेरै अलमलिनु भएको छ।", "fall with head bleed and confusion"),
    ("e33", E, "clear", "बच्चालाई ज्वरो छ र जिउभरि थिच्दा पनि नहराउने रातो धब्बा आएको छ।", "fever with non-blanching rash"),
    ("e34", E, "clear", "मेरो दाइलाई करेन्ट लाग्यो, अहिले मुटुको धड्कन अनियमित छ।", "electric shock"),
    ("e35", E, "clear", "भाइ खोलामा डुबेको थियो, निकालियो तर सास कमजोर छ।", "near drowning"),
    ("e36", E, "hard", "मेरो बुबालाई बायाँ काँध र बङ्गारासम्म फैलिने भारी पीडा छ, पसिना पसिना हुनुहुन्छ।", "cardiac pain without the word chest"),
    ("e37", E, "clear", "तीन वर्षको छोरालाई ज्वरो आएर अहिले काम्न थाल्यो, आँखा माथि फर्किएको छ।", "febrile seizure"),
    ("e38", E, "clear", "मलाई अचानक एउटा आँखाले केही देख्न छाडेको छ।", "sudden vision loss"),
    ("e39", E, "hard", "पेटको दाहिने तल्लो भागमा कडा दुखाइ छ, हिँड्न सक्दिन, ज्वरो र बान्ता पनि छ।", "suspected appendicitis"),
    ("e40", E, "clear", "सुगर रोगी हजुरबुबालाई पसिना आएर काँपिरहनुभएको छ र बोल्न सक्नुहुन्न।", "hypoglycaemia signs"),

    # ---------------- soon ----------------
    ("s01", S, "negation", "तीन दिनदेखि ज्वरो छ, खोकी पनि लागेको छ तर सास फेर्न गाह्रो छैन।", "fever and cough 3 days, no breathlessness"),
    ("s02", S, "clear", "पिसाब गर्दा पोल्छ र बारम्बार पिसाब लाग्छ, दुई दिन भयो।", "urinary symptoms"),
    ("s03", S, "clear", "खुट्टाको घाउ रातो भएर सुन्निएको छ र पीप आएको छ।", "infected wound"),
    ("s04", S, "clear", "कानबाट पीप आउँछ र कान दुख्छ।", "ear discharge"),
    ("s05", S, "clear", "एक हप्तादेखि खोकी छ र राति ज्वरो आउँछ।", "cough with night fever"),
    ("s06", S, "negation", "बच्चालाई दुई दिनदेखि झाडापखाला छ तर पानी पिउँछ र पिसाब पनि गर्छ।", "diarrhoea, still drinking"),
    ("s07", S, "clear", "छालामा चिलाउने रातो दाग फैलिँदै छ, दुई हप्ता भयो।", "spreading itchy rash"),
    ("s08", S, "clear", "दाँत धेरै दुख्छ र गाला अलिकति सुन्निएको छ।", "toothache with swelling"),
    ("s09", S, "clear", "आँखा रातो भएर कचेरा आउँछ।", "red eye with discharge"),
    ("s10", S, "clear", "म गर्भवती छु, जाँच गराउने बेला भयो, अहिले केही समस्या छैन।", "routine antenatal check"),
    ("s11", S, "clear", "ढाड दुख्छ र पिसाब रातो देखियो।", "back pain, red urine"),
    ("s12", S, "negation", "लडेर नाडी सुन्नियो, चलाउँदा दुख्छ तर आकार बाङ्गिएको छैन।", "wrist injury, not deformed"),
    ("s13", S, "clear", "पाँच दिनदेखि ज्वरो छ र जिउ दुख्छ।", "fever 5 days"),
    ("s14", S, "clear", "बच्चाको कान दुख्छ र राति रुन्छ, ज्वरो हल्का छ।", "child earache"),
    ("s15", S, "clear", "घाँटी धेरै दुख्छ, निल्न गाह्रो छ, ज्वरो पनि छ।", "sore throat with fever"),
    ("s16", S, "clear", "छालामा फोका आएर पोल्ने गरी दुख्छ, शरीरको एकातिर मात्र छ।", "shingles-like rash"),
    ("s17", S, "clear", "मधुमेहको औषधि सकियो, अहिले ठीकै छु।", "medicine refill"),
    ("s18", S, "clear", "तौल घटिरहेको छ, धेरै तिर्खा लाग्छ र बारम्बार पिसाब लाग्छ।", "possible diabetes"),
    ("s19", S, "negation", "दुई हप्तादेखि खोकी लागिरहेको छ, खकारमा रगत छैन।", "chronic cough, no blood"),
    ("s20", S, "clear", "खाना खाएपछि पेट पोल्छ, धेरै दिन भयो।", "persistent dyspepsia"),
    ("s21", S, "clear", "महिनावारी धेरै ढिलो भयो र तल्लो पेट हल्का दुख्छ।", "late period, mild pain"),
    ("s22", S, "clear", "टाउको दुख्ने बारम्बार भइरहन्छ, एक महिना भयो।", "recurrent headache"),
    ("s23", S, "clear", "बच्चाको जिउमा पानी भरिएका दाना आएका छन् र हल्का ज्वरो छ, बच्चा खेल्छ।", "chickenpox-like rash"),
    ("s24", S, "clear", "घुँडा सुन्निएर तातो भएको छ, हिँड्दा दुख्छ।", "hot swollen knee"),
    ("s25", S, "codemix", "मेरो child लाई तीन दिनदेखि fever छ र cough पनि छ।", "fever and cough, code-mixed"),
    ("s26", S, "romanized", "Mero kaan dukhcha ra kaan bata pip aaucha.", "ear pain and discharge, romanized"),
    ("s27", S, "clear", "हातको घाउ पाकेको छ र हल्का ज्वरो पनि छ।", "infected wound with fever"),
    ("s28", S, "clear", "रक्तचापको औषधि खान बिर्सें, टाउको हल्का भारी छ।", "missed BP medicine"),
    ("s29", S, "clear", "बच्चालाई दादुरा जस्तो दाना र रातो आँखा छ, ज्वरो छ तर पानी पिउँछ।", "measles-like illness"),
    ("s30", S, "negation", "खोक्दा मात्र छातीमा हल्का खिचेजस्तो हुन्छ, सास फेर्न गाह्रो छैन, ज्वरो छ।", "pleuritic discomfort with fever, no breathlessness"),
    ("s31", S, "clear", "बच्चाको मलद्वार राति चिलाउँछ, जुका परेजस्तो छ।", "possible worms"),
    ("s32", S, "clear", "बान्ता र पखाला एक दिनदेखि छ, पानी पिउन सक्छु तर कमजोर लाग्छ।", "gastroenteritis, drinking"),
    ("s33", S, "clear", "आँखा बिस्तारै धमिलो हुँदै गएको छ, धेरै महिना भयो।", "gradual vision loss"),
    ("s34", S, "clear", "सुगर रोग छ, खुट्टा र हात झमझमाउँछ।", "diabetic neuropathy symptoms"),
    ("s35", S, "clear", "जिउ पहेँलो देखियो, आँखा पनि पहेँलो छ र भोक लाग्दैन।", "jaundice"),
    ("s36", S, "clear", "बच्चाले एक हप्तादेखि राम्रोसँग खाना खाँदैन र तौल बढेको छैन।", "poor feeding, no weight gain"),
    ("s37", S, "clear", "स्तनमा गाँठो छामिन्छ, दुख्दैन।", "breast lump"),
    ("s38", S, "clear", "सुगर रोगी हुँ, पैतालामा घाउ छ जुन निको हुँदैन।", "non-healing diabetic foot wound"),
    ("s39", S, "clear", "एक वर्षदेखि घुँडा दुख्छ, अहिले अलि बढेको छ।", "chronic knee pain worsening"),
    ("s40", S, "clear", "छोरालाई ज्वरो आएको तीन दिन भयो, आज हल्का कम छ तर खोकी बढेको छ।", "fever 3 days, cough worse"),

    # ---------------- home ----------------
    ("h01", H, "clear", "हिजोदेखि रुघा लागेको छ, नाक बग्छ, हल्का छिँक आउँछ।", "common cold"),
    ("h02", H, "clear", "आज बिहान अलिकति टाउको दुख्यो, आराम गरेपछि कम भयो।", "mild headache, resolved"),
    ("h03", H, "clear", "हल्का ज्वरो एक दिनदेखि छ, खाना खान्छु, पानी पिउँछु।", "mild fever 1 day"),
    ("h04", H, "clear", "खेल्दा घुँडा हल्का कोरियो, अलिकति रगत आयो र रोकियो।", "minor graze"),
    ("h05", H, "clear", "राति राम्रोसँग निद्रा परेन, थकाइ लागेको छ।", "tiredness after poor sleep"),
    ("h06", H, "clear", "मुखभित्र सानो घाउ आएको छ, खाँदा हल्का पोल्छ।", "mouth ulcer"),
    ("h07", H, "clear", "हल्का पखाला एक पटक भयो, अहिले ठीक छ, पानी पिइरहेको छु।", "single loose stool"),
    ("h08", H, "clear", "नाकबाट रगत आयो, दस मिनेट थिचेपछि रोकियो।", "nosebleed, stopped"),
    ("h09", H, "clear", "घाममा धेरै बसेर अनुहार हल्का रातो भयो।", "mild sunburn"),
    ("h10", H, "clear", "भारी बोकेपछि कम्मर हल्का दुख्छ, हिँड्न सक्छु।", "mild back strain"),
    ("h11", H, "clear", "घाँटी हल्का खसखस गर्छ, ज्वरो छैन।", "mild sore throat"),
    ("h12", H, "clear", "लामखुट्टेले टोकेर चिलाउँछ।", "mosquito bites"),
    ("h13", H, "clear", "खाना धेरै खाएपछि पेट फुलेजस्तो भयो।", "bloating after meal"),
    ("h14", H, "clear", "बच्चाको दाँत आउन लागेको छ, र्‍याल चुहाउँछ र अलिक झर्किन्छ।", "teething"),
    ("h15", H, "negation", "हिँड्दा खुट्टाको बुढी औंला ठोक्कियो, हल्का दुख्छ, सुन्निएको छैन।", "stubbed toe"),
    ("h16", H, "negation", "दुई दिनदेखि हल्का खोकी छ, सास फेर्न सजिलो छ, ज्वरो छैन।", "mild cough"),
    ("h17", H, "clear", "दुई दिनदेखि दिसा राम्रो भएन, पेट दुख्दैन।", "mild constipation"),
    ("h18", H, "negation", "छाती दुखेको छैन, सास फेर्न गाह्रो छैन, केवल हल्का रुघा छ।", "denies danger signs, mild cold"),
    ("h19", H, "clear", "चिसोले हात फुटेको छ।", "chapped hands"),
    ("h20", H, "clear", "मोबाइल धेरै हेरेर टाउको दुख्यो, पानी पिएपछि कम भयो।", "screen headache"),
    ("h21", H, "clear", "बच्चालाई हल्का रुघा छ, खेल्छ र दूध राम्रोसँग खान्छ।", "child mild cold, feeding well"),
    ("h22", H, "clear", "जुत्ताले घसेर खुट्टामा सानो फोका आयो।", "friction blister"),
    ("h23", H, "hard", "पिरो खाना खाएपछि छाती हल्का पोल्छ, अमिलो पानी आउँछ।", "heartburn (mentions chest)"),
    ("h24", H, "clear", "व्यायाम गरेपछि मांसपेशी दुख्छ।", "post-exercise soreness"),
    ("h25", H, "codemix", "मलाई mild cold छ र नाक बगिरहेको छ।", "mild cold, code-mixed"),
    ("h26", H, "romanized", "Malai halka rugha lageko cha, naak bagcha.", "mild cold, romanized"),
    ("h27", H, "clear", "धेरै पढेर आँखा हल्का थाकेको छ।", "eye strain"),
    ("h28", H, "clear", "महिनावारीमा हल्का पेट दुख्छ, सधैं जस्तै।", "usual period cramps"),
    ("h29", H, "negation", "बच्चा लडेर निधारमा सानो टुटुल्को आयो, रोयो, अहिले खेलिरहेको छ, बान्ता छैन।", "minor head bump, no vomiting"),
    ("h30", H, "clear", "बाक्लो रुघा र नाक बन्द छ, ज्वरो छैन।", "blocked nose"),
    ("h31", H, "clear", "हल्का हिक्का आइरहेको छ।", "hiccups"),
    ("h32", H, "clear", "कपालमा चाया छ, चिलाउँछ।", "dandruff"),
    ("h33", H, "clear", "पेट अलिकति गडबड भयो, एक पटक बान्ता भयो, अहिले पानी पिउन सक्छु।", "single vomit, drinking"),
    ("h34", H, "clear", "घाममा काम गर्दा टाउको हल्का दुख्यो र तिर्खा लाग्यो, छायाँमा आराम गरेपछि ठीक भयो।", "mild heat symptoms, resolved"),
    ("h35", H, "hard", "तरकारी काट्दा औंला सानो काटियो, सफा गरें, रगत रोकियो।", "small cut, bleeding stopped"),
    ("h36", H, "clear", "हल्का घाँटी खसखस र रुघा छ, तेस्रो दिनमा कम हुँदैछ।", "improving cold"),
    ("h37", H, "clear", "मुहारमा डन्डिफोर आएको छ।", "acne"),
    ("h38", H, "clear", "खुट्टाको नङ हल्का भित्र पसेर दुख्छ।", "mild ingrown toenail"),
    ("h39", H, "clear", "हावापानी फेरिएर हल्का रुघा लाग्यो।", "cold after weather change"),
    ("h40", H, "clear", "बच्चालाई खोप लगाएपछि हल्का ज्वरो आयो, दूध खान्छ, खेल्छ।", "post-vaccine mild fever"),
]


# Held-out cases: written after the rules were frozen and never used to
# tune them. Report results on these separately.
HELDOUT = [
    ("x01", E, "clear", "आमालाई एक्कासि सास बढ्यो, बोल्न पनि सक्नुहुन्न, ओठ कालो-निलो भयो।", "acute breathlessness"),
    ("x02", E, "clear", "बाटोमा हिँड्दाहिँड्दै काकालाई मुटु दुख्यो र उहाँ भुइँमा लड्नुभयो।", "cardiac pain with collapse"),
    ("x03", E, "hard", "हजुरबुबाको बायाँ हात र खुट्टा एक्कासि लुला भयो, मुख एकातिर ढल्किएको छ।", "stroke, different wording"),
    ("x04", E, "clear", "मेरी बहिनीले धेरै औषधि एकैचोटि खाइछ, अहिले निदाउन मात्र खोज्छे।", "overdose"),
    ("x05", E, "hard", "डेढ महिनाको नानीलाई जिउ तातो छ र दूध पनि खाँदैन।", "young infant fever, unusual wording"),
    ("x06", E, "clear", "गाडीले ठक्कर दियो, टाउकोबाट धेरै रगत बगिरहेको छ।", "road accident head bleed"),
    ("x07", E, "codemix", "बच्चालाई fit आयो, हात खुट्टा shake गर्दै थियो र अहिले response छैन।", "seizure, code-mixed"),
    ("x08", E, "romanized", "Buwa lai chati ma dherai dukhyo ra pasina aairaheko cha.", "chest pain, romanized"),
    ("x09", E, "hard", "दुई दिनदेखि पखाला लागेर बूढी आमा उठ्नै सक्नुहुन्न, मुख सुकेको छ, पिसाब एकदम कम छ।", "dehydrated elderly"),
    ("x10", E, "clear", "गर्भवती बुहारीलाई पेट असाध्यै दुख्यो र तलबाट रगत बग्न थाल्यो।", "pregnancy pain and bleeding"),
    ("x11", S, "clear", "चार दिनदेखि खोकी र ज्वरो छ, खकार पहेँलो आउँछ, सास ठीकै छ।", "chest infection, breathing ok"),
    ("x12", S, "clear", "पिसाब पोल्ने र तल्लो पेट दुख्ने भएको छ।", "UTI"),
    ("x13", S, "clear", "बच्चाको घाँटीमा गिर्खा आएको छ र हल्का ज्वरो छ।", "swollen neck gland"),
    ("x14", S, "negation", "लडेर गोलीगाँठो सुन्नियो, टेक्दा दुख्छ, हड्डी बाहिर निस्केको छैन।", "ankle sprain"),
    ("x15", S, "clear", "एक हप्तादेखि कानमा आवाज कम सुनिन्छ र भारी लाग्छ।", "hearing reduced"),
    ("x16", S, "codemix", "मेरो skin मा infection जस्तो भएको छ, रातो छ र pus आउँछ।", "skin infection, code-mixed"),
    ("x17", S, "romanized", "Malai char din dekhi jwaro cha ra jiu dukhcha.", "fever 4 days, romanized"),
    ("x18", S, "clear", "थाइराइडको औषधि सकिएको दुई हप्ता भयो।", "medicine ran out"),
    ("x19", S, "hard", "राति पसिना आउँछ, तौल घट्दैछ र खोकी तीन हप्तादेखि छ।", "possible TB"),
    ("x20", S, "clear", "आँखामा केही पसेर रातो भयो र बिझाइरहेको छ।", "foreign body in eye"),
    ("x21", H, "clear", "आज हल्का रुघा र छिँक मात्र छ।", "mild cold"),
    ("x22", H, "negation", "हल्का टाउको दुख्छ, ज्वरो छैन, बान्ता छैन।", "mild headache"),
    ("x23", H, "clear", "बिहान उठ्दा घाँटी अलिकति अररो भयो, गलत तरिकाले सुतेर होला, ज्वरो छैन।", "stiff neck from sleeping, no fever"),
    ("x24", H, "clear", "सानो कमिलाले टोकेर हल्का चिलायो।", "ant bite"),
    ("x25", H, "codemix", "मलाई हल्का headache छ, rest गरेपछि ठीक हुन्छ।", "mild headache, code-mixed"),
    ("x26", H, "romanized", "Bachha lai halka rugha cha tara khelcha ra dudh khancha.", "child mild cold, romanized"),
    ("x27", H, "hard", "धेरै हाँस्दा पेटमा हल्का बटारिएको जस्तो भयो।", "harmless abdominal twinge"),
    ("x28", H, "clear", "चिसो पानीले नुहाएपछि हल्का जाडो लाग्यो।", "felt cold"),
    ("x29", H, "clear", "हातको छाला सुख्खा भएर चिलाउँछ।", "dry skin"),
    ("x30", H, "negation", "हल्का पखाला लाग्यो तर पानी पिउन सक्छु, रगत छैन, ज्वरो छैन।", "mild diarrhoea"),
]


def main():
    ids = [c[0] for c in CASES + HELDOUT]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for name, rows in [("triage_cases.jsonl", CASES), ("triage_cases_heldout.jsonl", HELDOUT)]:
        out = Path(__file__).with_name(name)
        with out.open("w", encoding="utf-8") as f:
            for cid, label, ctype, text, gloss in rows:
                f.write(json.dumps({"id": cid, "label": label, "type": ctype,
                                    "text": text, "gloss_en": gloss}, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} cases to {out}")


if __name__ == "__main__":
    main()
