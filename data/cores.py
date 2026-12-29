"""Hand-written core ticket templates (German), one list per category.

Each entry: (ticket_text, one_sentence_summary). Slots: {produkt} {dienst} {nr} {datum} {betrag} {tage}.
The LAST THREE templates of each category are reserved for the test set only
(template-disjoint split, see generate_dataset.py). Written by Claude (an LLM) and
reviewed by a script for slot errors; NOT real customer data.
"""

CORES = {
"Rechnung": [
 ("auf meiner Rechnung {nr} wurde mir der Betrag von {betrag} Euro berechnet, vereinbart waren aber deutlich weniger.",
  "Der Kunde beanstandet, dass Rechnung {nr} einen höheren Betrag als vereinbart ausweist."),
 ("ich wurde für das {produkt} zweimal belastet, einmal am {datum} und noch einmal wenige Tage später.",
  "Der Kunde wurde für das {produkt} doppelt belastet."),
 ("die Rechnung {nr} enthält eine Position, die ich nie bestellt habe, nämlich Versandschutz für {betrag} Euro.",
  "Der Kunde bemängelt eine nicht bestellte Position auf Rechnung {nr}."),
 ("ich habe bisher keine Rechnung für meine Bestellung vom {datum} erhalten und brauche sie für die Steuer.",
  "Der Kunde hat für seine Bestellung vom {datum} noch keine Rechnung erhalten."),
 ("Sie haben mir eine Mahnung über {betrag} Euro geschickt, obwohl ich die Rechnung {nr} schon bezahlt habe.",
  "Der Kunde erhielt eine Mahnung trotz bereits bezahlter Rechnung {nr}."),
 ("auf meinem Kontoauszug steht eine Abbuchung von {betrag} Euro, die ich nicht zuordnen kann.",
  "Der Kunde kann eine Abbuchung von {betrag} Euro nicht zuordnen."),
 ("bitte senden Sie mir die Rechnung {nr} mit meiner Firmenadresse und der Umsatzsteuer-ID noch einmal zu.",
  "Der Kunde bittet um eine korrigierte Rechnung {nr} mit Firmenadresse und USt-ID."),
 ("der Rabattcode wurde bei der Rechnung {nr} nicht abgezogen, obwohl er im Warenkorb gültig war.",
  "Der Kunde meldet, dass ein gültiger Rabattcode auf Rechnung {nr} nicht berücksichtigt wurde."),
 ("die Mehrwertsteuer auf Rechnung {nr} ist falsch ausgewiesen, es wurden 19 statt 7 Prozent berechnet.",
  "Der Kunde meldet einen falschen Mehrwertsteuersatz auf Rechnung {nr}."),
 ("ich möchte meine Rechnung {nr} in zwei Raten zahlen, weil ich gerade knapp bei Kasse bin. Ist das möglich?",
  "Der Kunde fragt nach einer Ratenzahlung für Rechnung {nr}."),
],
"Technik": [
 ("mein {dienst} fällt seit {tage} Tagen immer wieder aus, die Verbindung bricht mehrmals täglich ab.",
  "Der {dienst} des Kunden fällt seit {tage} Tagen wiederholt aus."),
 ("die App stürzt beim Öffnen sofort ab, auch nach einer Neuinstallation auf meinem Handy.",
  "Die App stürzt beim Start ab, auch nach Neuinstallation."),
 ("mein {produkt} lässt sich nicht mehr einschalten, nicht einmal die Kontrollleuchte reagiert.",
  "Das {produkt} des Kunden lässt sich nicht mehr einschalten."),
 ("im Checkout kommt bei der Bezahlung immer die Fehlermeldung 'Zeitüberschreitung', egal welchen Browser ich nehme.",
  "Im Checkout erscheint beim Bezahlen dauerhaft eine Zeitüberschreitung."),
 ("das Update auf die neue Firmware ist bei meinem {produkt} mittendrin hängen geblieben, seitdem startet es nur noch neu.",
  "Das {produkt} hängt nach einem abgebrochenen Firmware-Update in einer Neustartschleife."),
 ("die Webseite zeigt mir beim Öffnen meines Kundenbereichs nur eine weiße Seite an.",
  "Der Kundenbereich der Webseite lädt nur eine leere Seite."),
 ("mein {produkt} macht seit gestern ein lautes Brummen und zeigt den Fehlercode E{tage}.",
  "Das {produkt} brummt laut und zeigt einen Fehlercode an."),
 ("das WLAN von meinem {produkt} verbindet sich nicht mehr mit dem Router, obwohl das Passwort stimmt.",
  "Das {produkt} verbindet sich trotz korrektem Passwort nicht mehr mit dem WLAN."),
 ("der Akku von meinem {produkt} ist nach dem letzten Update innerhalb von zwei Stunden leer.",
  "Der Akku vom {produkt} entlädt sich seit dem letzten Update extrem schnell."),
 ("die Synchronisierung zwischen der App und meinem {produkt} funktioniert nicht, die Daten werden nicht übertragen.",
  "Die Synchronisierung zwischen App und {produkt} überträgt keine Daten."),
],
"Lieferung": [
 ("meine Bestellung {nr} vom {datum} ist noch nicht angekommen, laut Sendungsverfolgung liegt sie seit {tage} Tagen im Paketzentrum.",
  "Die Bestellung {nr} ist seit {tage} Tagen im Paketzentrum und nicht zugestellt."),
 ("das Paket wurde laut Status zugestellt, aber bei mir ist nichts angekommen und auch die Nachbarn haben nichts.",
  "Das Paket gilt als zugestellt, ist beim Kunden aber nicht angekommen."),
 ("ich habe nur einen Teil meiner Bestellung {nr} erhalten, das {produkt} fehlt im Paket.",
  "Bei Bestellung {nr} fehlt das {produkt} in der Lieferung."),
 ("der Karton war bei der Lieferung stark beschädigt und das {produkt} ist verkratzt.",
  "Das {produkt} kam durch einen beschädigten Karton mit Kratzern an."),
 ("ich möchte die Lieferadresse meiner Bestellung {nr} ändern, ich bin umgezogen.",
  "Der Kunde möchte die Lieferadresse der Bestellung {nr} ändern."),
 ("der Paketdienst hat dreimal vergeblich geklingelt, ich war aber zuhause. Bitte um einen neuen Zustellversuch.",
  "Der Kunde bittet um einen neuen Zustellversuch nach drei gescheiterten Versuchen."),
 ("mir wurde ein falsches Produkt geliefert, bestellt war ein {produkt}, angekommen ist etwas ganz anderes.",
  "Es wurde ein falsches Produkt statt des bestellten {produkt} geliefert."),
 ("als Liefertermin war der {datum} genannt, jetzt steht plötzlich ein Datum zwei Wochen später im Konto.",
  "Der Liefertermin der Bestellung wurde ohne Hinweis um zwei Wochen verschoben."),
 ("der Versand ins Ausland nach Österreich wird im Shop nicht angeboten, obwohl auf der Webseite das Gegenteil steht.",
  "Der Kunde meldet, dass der Versand nach Österreich entgegen der Webseite nicht möglich ist."),
 ("das Paket wurde ohne meine Zustimmung bei einem Nachbarn abgegeben, den ich gar nicht kenne.",
  "Das Paket wurde bei einem fremden Nachbarn abgegeben."),
],
"Retoure": [
 ("ich möchte das {produkt} aus Bestellung {nr} zurückschicken, es entspricht nicht meinen Erwartungen.",
  "Der Kunde möchte das {produkt} aus Bestellung {nr} zurücksenden."),
 ("ich habe das {produkt} vor {tage} Tagen zurückgeschickt, aber die Erstattung von {betrag} Euro ist noch nicht auf meinem Konto.",
  "Die Erstattung von {betrag} Euro für das zurückgesendete {produkt} steht noch aus."),
 ("das {produkt} ist defekt angekommen, ich bitte um einen Umtausch gegen ein neues Gerät.",
  "Der Kunde bittet um Umtausch des defekten {produkt}."),
 ("ich finde das Retourenlabel nicht in meinem Kundenkonto, wie kann ich ein neues bekommen?",
  "Der Kunde findet das Retourenlabel nicht und bittet um ein neues."),
 ("Sie haben meine Rücksendung abgelehnt mit der Begründung, das {produkt} sei benutzt gewesen. Das stimmt nicht.",
  "Die Rücksendung vom {produkt} wurde abgelehnt, der Kunde widerspricht der Begründung."),
 ("ich möchte die Garantie für mein {produkt} nutzen, es ist nach {tage} Monaten kaputtgegangen.",
  "Der Kunde möchte für sein defektes {produkt} die Garantie in Anspruch nehmen."),
 ("ich habe nur das {produkt} aus meiner Bestellung zurückgesendet, aber die Gutschrift enthält auch die Versandkosten nicht.",
  "Die Gutschrift für das zurückgesendete {produkt} enthält die Versandkosten nicht."),
 ("ich möchte lieber einen Gutschein statt einer Geldrückerstattung für das zurückgeschickte {produkt}.",
  "Der Kunde wünscht für das zurückgesendete {produkt} einen Gutschein statt Geld."),
 ("die 14 Tage Widerrufsfrist für Bestellung {nr} sind gestern abgelaufen, ich war im Krankenhaus. Kann ich noch widerrufen?",
  "Der Kunde fragt nach einem Widerruf der Bestellung {nr} nach Ablauf der Frist."),
 ("das Ersatzgerät, das Sie mir für mein {produkt} geschickt haben, hat denselben Defekt wie das erste.",
  "Das Ersatzgerät für das {produkt} weist denselben Defekt auf."),
],
"Vertrag": [
 ("ich möchte meinen {dienst}-Vertrag zum nächstmöglichen Termin kündigen, Vertragsnummer {nr}.",
  "Der Kunde möchte den {dienst}-Vertrag {nr} zum nächstmöglichen Termin kündigen."),
 ("ich habe fristgerecht gekündigt, aber Sie haben mir gerade wieder eine Rechnung für den {dienst} geschickt.",
  "Der Kunde erhält trotz fristgerechter Kündigung weiter Rechnungen für den {dienst}."),
 ("ich möchte meinen {dienst} auf einen günstigeren Tarif umstellen, wie ist das möglich?",
  "Der Kunde möchte seinen {dienst} auf einen günstigeren Tarif umstellen."),
 ("die Vertragslaufzeit von meinem {dienst} hat sich automatisch um ein Jahr verlängert, darüber wurde ich nicht informiert.",
  "Der {dienst} wurde ohne Information automatisch um ein Jahr verlängert."),
 ("ich ziehe zum {datum} um, kann ich meinen {dienst} an die neue Adresse mitnehmen?",
  "Der Kunde fragt, ob er seinen {dienst} bei einem Umzug mitnehmen kann."),
 ("ich bitte um eine schriftliche Bestätigung meiner Kündigung für Vertrag {nr}.",
  "Der Kunde bittet um eine schriftliche Kündigungsbestätigung für Vertrag {nr}."),
 ("in meinem Vertrag {nr} steht eine Preiserhöhung, der ich nicht zugestimmt habe. Ist das zulässig?",
  "Der Kunde widerspricht einer Preiserhöhung in Vertrag {nr}."),
 ("ich würde gern ein zweites Paket zu meinem bestehenden {dienst} hinzubuchen, was kostet das?",
  "Der Kunde möchte sein bestehendes {dienst}-Paket um eine Zusatzoption erweitern."),
 ("ich möchte den Vertrag {nr} auf meine Frau umschreiben lassen, sie übernimmt den {dienst} ab nächstem Monat.",
  "Der Kunde möchte Vertrag {nr} auf eine andere Person umschreiben lassen."),
 ("wegen eines Sonderkündigungsrechts nach der Preiserhöhung kündige ich meinen {dienst}, bitte um Bestätigung.",
  "Der Kunde kündigt seinen {dienst} per Sonderkündigungsrecht nach einer Preiserhöhung."),
],
"Konto": [
 ("ich kann mich nicht mehr in mein Kundenkonto einloggen, das Passwort wird als falsch angezeigt.",
  "Der Kunde kann sich nicht mehr in sein Kundenkonto einloggen."),
 ("die E-Mail zum Zurücksetzen meines Passworts kommt nicht an, auch nicht im Spam-Ordner.",
  "Die E-Mail zum Passwort-Reset kommt beim Kunden nicht an."),
 ("mein Konto wurde gesperrt, ohne dass ich eine Begründung bekommen habe.",
  "Das Kundenkonto wurde ohne Begründung gesperrt."),
 ("der Code für die Zwei-Faktor-Authentifizierung wird nicht mehr per SMS zugestellt, ich habe eine neue Nummer.",
  "Der 2FA-Code kommt nicht mehr an, weil sich die Telefonnummer geändert hat."),
 ("ich möchte meine E-Mail-Adresse im Konto ändern, die alte Adresse gibt es nicht mehr.",
  "Der Kunde möchte die E-Mail-Adresse seines Kontos ändern."),
 ("ich möchte mein Kundenkonto samt aller Daten löschen lassen, bitte bestätigen Sie die Löschung nach DSGVO.",
  "Der Kunde verlangt die Löschung seines Kontos und seiner Daten nach DSGVO."),
 ("jemand hat sich ohne mein Wissen in mein Konto eingeloggt, in der Bestellhistorie sind Käufe, die nicht von mir stammen.",
  "Der Kunde vermutet unbefugten Zugriff auf sein Konto mit fremden Bestellungen."),
 ("beim Registrieren erscheint immer die Meldung, die E-Mail-Adresse sei schon vergeben, aber ich habe nie ein Konto gehabt.",
  "Die Registrierung scheitert, da die E-Mail-Adresse angeblich schon vergeben ist."),
 ("in meinem Profil wird der falsche Nachname angezeigt, ich kann ihn selbst nicht ändern.",
  "Der Kunde kann einen falsch angezeigten Nachnamen im Profil nicht selbst ändern."),
 ("ich habe meinen Benutzernamen vergessen und weiß nicht, mit welcher Adresse ich mich damals angemeldet habe.",
  "Der Kunde hat seinen Benutzernamen vergessen und bittet um Hilfe beim Login."),
],
"Produktberatung": [
 ("ich überlege, ein {produkt} zu kaufen, und möchte wissen, ob es mit meinem bisherigen Zubehör kompatibel ist.",
  "Der Kunde fragt nach der Kompatibilität vom {produkt} mit seinem Zubehör."),
 ("was ist der Unterschied zwischen den beiden Modellen vom {produkt}? Auf der Seite finde ich dazu keine klare Angabe.",
  "Der Kunde fragt nach den Unterschieden zwischen zwei Modellen des Produkts {produkt}."),
 ("ist das {produkt} auch für den Einsatz im Freien geeignet und wie hoch ist die Schutzklasse?",
  "Der Kunde fragt, ob das {produkt} im Freien einsetzbar ist und welche Schutzklasse es hat."),
 ("wann ist das {produkt} wieder lieferbar? Im Shop steht nur 'derzeit nicht verfügbar'.",
  "Der Kunde fragt, wann das {produkt} wieder lieferbar ist."),
 ("gibt es für das {produkt} eine Bedienungsanleitung auf Deutsch zum Herunterladen?",
  "Der Kunde sucht eine deutsche Bedienungsanleitung für das {produkt}."),
 ("wie lange gilt die Herstellergarantie bei einem {produkt} und was deckt sie ab?",
  "Der Kunde fragt nach Dauer und Umfang der Garantie für das {produkt}."),
 ("ich suche ein {produkt} für den Einsatz im Büro mit maximal {betrag} Euro Budget, was empfehlen Sie?",
  "Der Kunde bittet um eine Empfehlung für ein {produkt} im Büro mit begrenztem Budget."),
 ("welche Maße hat das {produkt}, passt es in einen Schrank mit 60 Zentimetern Breite?",
  "Der Kunde fragt nach den Maßen vom {produkt} für einen schmalen Schrank."),
 ("bietet Ihr Shop zum {produkt} auch einen Aufbau- oder Installationsservice an?",
  "Der Kunde fragt nach einem Installationsservice für das {produkt}."),
 ("ist das {produkt} für Allergiker geeignet und welche Materialien wurden verwendet?",
  "Der Kunde fragt, ob das {produkt} für Allergiker geeignet ist und aus welchen Materialien es besteht."),
],
}

# Short, category-flavoured sentences inserted as *distractors* into tickets of OTHER
# categories to make keyword-matching harder (they do not change the label).
DISTRACTORS = {
"Rechnung": ["Die Rechnung habe ich übrigens schon bezahlt.", "Die Zahlung per Lastschrift hat soweit funktioniert.", "Den Betrag habe ich bereits überwiesen."],
"Technik": ["Technisch lief sonst bisher alles einwandfrei.", "Die App habe ich zuletzt auf die neueste Version aktualisiert.", "Mein Router funktioniert ansonsten normal."],
"Lieferung": ["Die Lieferung selbst kam damals pünktlich an.", "Das Paket war ordentlich verpackt.", "Der Versand hat damals problemlos geklappt."],
"Retoure": ["Eine Rücksendung plane ich derzeit nicht.", "Zurückschicken möchte ich nichts.", "Ein Umtausch kommt für mich nicht infrage."],
"Vertrag": ["Kündigen möchte ich den Vertrag nicht.", "An meinem Tarif möchte ich nichts ändern.", "Der Vertrag läuft ja noch bis Ende nächsten Jahres."],
"Konto": ["Mit meinem Login hatte ich bisher keine Probleme.", "Mein Konto funktioniert ansonsten ganz normal.", "Die Anmeldung klappt soweit."],
"Produktberatung": ["Mit dem Produkt selbst bin ich bisher sehr zufrieden.", "An der Qualität gibt es nichts auszusetzen.", "Das Produkt gefällt mir an sich gut."],
}

GREETINGS_TRAIN = ["Sehr geehrte Damen und Herren,", "Guten Tag,", "Hallo,", "Hallo liebes Support-Team,", "Guten Morgen,", "Liebes Service-Team,", ""]
GREETINGS_TEST = ["Sehr geehrtes Serviceteam,", "Moin,", "Hallo zusammen,", "Guten Abend,", "Grüß Gott,", ""]
CLOSERS_TRAIN = ["Mit freundlichen Grüßen, {name}", "Viele Grüße, {name}", "Danke und Gruß, {name}", "Vielen Dank im Voraus! {name}", "LG {name}", ""]
CLOSERS_TEST = ["Beste Grüße, {name}", "Freundliche Grüße {name}", "Danke vorab, {name}", "Schöne Grüße, {name}", ""]
NAMES = ["Anna Becker", "Jonas Keller", "Lea Schmitt", "Murat Yilmaz", "Sabine Krüger", "Tobias Neumann", "Katarina Novak", "Felix Hartmann", "Ines Vogel", "Stefan Lorenz", "Mira Hoffmann", "Daniel Roth", "Jana Wolf", "Ahmed Haddad", "Clara Busch"]
PRODUKTE = ["Smartphone", "Laptop", "Fahrrad", "Tablet", "Notebook", "Headset", "Radio", "Navigationsgerät", "Handy", "Bügeleisen", "Ladekabel", "Smart-Home-Gerät"]
DIENSTE = ["Internetanschluss", "Mobilfunktarif", "Stromvertrag", "DSL-Anschluss", "Handyvertrag", "Gastarif"]

# Urgency cue sentences. Labelling rule (documented in README):
#  hoch   = explicit time pressure, business/safety/legal impact, or repeated escalation
#  mittel = normal request, mild wish for timely answer, or no cue at all
#  niedrig= explicitly no hurry / purely informational
URGENCY = {
"hoch": {
  "train": ["Das ist sehr dringend, bitte melden Sie sich noch heute.", "Mein Geschäft steht deshalb komplett still, ich brauche sofort eine Lösung.", "Das ist jetzt schon die dritte Nachricht dazu, bitte endlich handeln!", "Wenn das nicht bis morgen gelöst ist, schalte ich meinen Anwalt ein.", "Ich brauche das dringend noch diese Woche für einen wichtigen Termin.", "Bitte um sofortige Bearbeitung, es geht um eine Frist, die morgen abläuft.", "Ich bin extrem verärgert und erwarte noch heute eine Antwort."],
  "test": ["Das ist ein Notfall, ich bin auf eine schnelle Lösung angewiesen!", "Die Frist läuft übermorgen ab, daher bitte umgehend bearbeiten.", "Ich warte jetzt seit Wochen, das ist inakzeptabel, bitte heute noch zurückrufen.", "Ohne schnelle Hilfe entsteht mir ein erheblicher finanzieller Schaden."]},
"mittel": {
  "train": ["Über eine Rückmeldung in den nächsten Tagen würde ich mich freuen.", "Bitte um Rückmeldung, sobald es Ihnen möglich ist.", "Ich bitte um Klärung.", "Könnten Sie sich das bitte ansehen?", "", "", ""],
  "test": ["Ich freue mich auf Ihre Rückmeldung innerhalb der nächsten Woche.", "Bitte kümmern Sie sich zeitnah darum.", "Danke für Ihre Unterstützung.", "", ""]},
"niedrig": {
  "train": ["Es eilt nicht, ich wollte es nur einmal angesprochen haben.", "Keine Eile, antworten Sie gern, wenn Sie Zeit haben.", "Das ist nicht dringend, mich interessiert es nur.", "Ich habe Zeit, bitte lassen Sie sich nicht stressen.", "Das hat keine Priorität, ich frage nur vorsorglich nach."],
  "test": ["Zeitlich bin ich völlig flexibel, es besteht kein Druck.", "Eine Antwort bis nächsten Monat reicht völlig aus.", "Nur zur Information, ich benötige keine schnelle Antwort."]},
}
