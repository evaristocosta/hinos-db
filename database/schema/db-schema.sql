CREATE TABLE "autor" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "nome" TEXT NOT NULL,
  "nacionalidade" TEXT
);

CREATE TABLE "autor_acao" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "acao" TEXT NOT NULL
);

CREATE TABLE "categoria" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "nome" TEXT NOT NULL,
  "descricao" TEXT
);

CREATE TABLE "coletanea" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "nome" TEXT NOT NULL,
  "apelido" TEXT NOT NULL,
  "descricao" TEXT,
  "arquivo" TEXT
);

CREATE TABLE "hino" (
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

CREATE TABLE "hino_autor" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hino_id" INTEGER NOT NULL,
  "autor_id" INTEGER NOT NULL,
  "autor_acao_id" INTEGER NOT NULL,
  FOREIGN KEY ("autor_id") REFERENCES "autor" ("id"),
  FOREIGN KEY ("hino_id") REFERENCES "hino" ("id"),
  FOREIGN KEY ("autor_acao_id") REFERENCES "autor_acao" ("id")
);

CREATE TABLE "hino_coletanea" (
  "id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  "hino_id" INTEGER NOT NULL,
  "hino_numero" TEXT,
  "coletanea_id" INTEGER NOT NULL,
  "categoria_id" INTEGER,
  FOREIGN KEY ("hino_id") REFERENCES "hino" ("id"),
  FOREIGN KEY ("coletanea_id") REFERENCES "coletanea" ("id"),
  FOREIGN KEY ("categoria_id") REFERENCES "categoria" ("id")
);
