-- Migration 013: Move "categoria_id" from "hino" to "hino_coletanea"
-- so that the same hymn can belong to different categories across collections.

PRAGMA foreign_keys = OFF;

-- ============================================
-- 1. Recreate "hino_coletanea" with "categoria_id" and its foreign key
-- ============================================

CREATE TABLE IF NOT EXISTS "hino_coletanea_new" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hino_id" INTEGER NOT NULL,
  "hino_numero" TEXT,
  "coletanea_id" INTEGER NOT NULL,
  "categoria_id" INTEGER,
  FOREIGN KEY ("hino_id") REFERENCES "hino" ("id"),
  FOREIGN KEY ("coletanea_id") REFERENCES "coletanea" ("id"),
  FOREIGN KEY ("categoria_id") REFERENCES "categoria" ("id")
);

INSERT INTO "hino_coletanea_new" (
    "id", "hino_id", "hino_numero", "coletanea_id", "categoria_id"
)
SELECT
    hc."id", hc."hino_id", hc."hino_numero", hc."coletanea_id", h."categoria_id"
FROM "hino_coletanea" hc
LEFT JOIN "hino" h ON h."id" = hc."hino_id";

DROP TABLE "hino_coletanea";

ALTER TABLE "hino_coletanea_new" RENAME TO "hino_coletanea";

-- ============================================
-- 2. Recreate "hino" without "categoria_id"
-- ============================================

CREATE TABLE IF NOT EXISTS "hino_new" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "nome" TEXT NOT NULL,
  "nome_pt" TEXT,
  "idioma" TEXT,
  "texto" TEXT,
  "texto_processado" TEXT,
  "tom" TEXT,
  "texto_cifra" TEXT,
  "cifra" TEXT,
  "ano_composicao" INTEGER,
  "date_insert" DATETIME NOT NULL,
  "date_update" DATETIME NOT NULL
);

INSERT INTO "hino_new" (
    "id", "nome", "nome_pt", "idioma", "texto", "texto_processado",
    "tom", "texto_cifra", "cifra", "ano_composicao",
    "date_insert", "date_update"
)
SELECT
    "id", "nome", "nome_pt", "idioma", "texto", "texto_processado",
    "tom", "texto_cifra", "cifra", "ano_composicao",
    "date_insert", "date_update"
FROM "hino";

DROP TABLE "hino";

ALTER TABLE "hino_new" RENAME TO "hino";

PRAGMA foreign_keys = ON;
