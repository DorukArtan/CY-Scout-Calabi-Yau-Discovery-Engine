# CY-Scout analiz sözleşmesi

CY-Scout üç farklı bilgi türünü birbirinden ayırır. Matris biçimi ve yapısal tür
açıklaması deterministik kurallarla elde edilir. h11 ve h21 değerleri V4 makine
öğrenimi modelinin tahminidir. Bilinen CICY kayıtlarına yakınlık ise modelin ölçekli
192 boyutlu özellik uzayındaki Öklid uzaklığıyla hesaplanan sezgisel bir benzerlik
sinyalidir.

# Üç boyutlu görünüm

Üç boyutlu harita, 192 boyutlu model embeddinglerinin PCA ile üç bileşene
indirgenmiş görsel projeksiyonudur. Kullanıcı matrisi aynı V4 modelinden geçirilen
embedding üzerinden bu projeksiyona yerleştirilir. Haritadaki görsel yakınlık veya
örtüşme fiziksel uzay, moduli uzayı, matris kimliği ya da matematiksel eşdeğerlik
kanıtı değildir.

# Foundry Local'in rolü

Foundry Local, doğrulanmış analiz kanıtını ve izin verilen bilimsel kaynak
parçalarını daha okunabilir bir açıklamaya dönüştürür. Tahmin modelini çalıştırmaz,
h11 veya h21 değerlerini değiştiremez ve yeni bir matematiksel sonuç doğrulayamaz.
Yanıt bir kaynak parçasıyla desteklenemiyorsa sistem güvenli biçimde cevap vermemeyi
tercih eder.

# Sınırlamalar

Deterministik biçim kontrolü, bir CICY tarzı konfigürasyonun tüm matematiksel
özelliklerini kanıtlamaz. ML tahmini ve embedding yakınlığı da bilimsel doğrulama
yerine geçmez. CY-Scout keşif ve ön inceleme aracıdır; araştırma sonucu bağımsız
matematiksel yöntemlerle doğrulanmalıdır.
