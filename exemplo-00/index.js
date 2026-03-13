import tf from "@tensorflow/tfjs"

async function trainModel(inputsXs, outputsYs) {
    const model = tf.sequential()

    // Primeira camada da rede
    // entrada de 7 posicoes (idade normalizada + 3 cores + 3 localizacoes)

    // 80 neuronios = aqui coloquei tudo isso, pq tem pouca base de treina
    // quanto mais neuronios, mais complexidade a rede pode aprender
    // e consequentemente, mais tempo de treinamento.

    // A ReLU age como um filtro
    // É como se ela deixasse somente os dados interessantes seguirem viagem na rede
    // Se a informacao chegou nesse neuronio é positiva, passa a frente
    // se for zero ou negativa, nao passa.
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: "relu" }))

    // Saida: 3 neuronios
    // um para cada categoria (premium, medium, basic)
    model.add(tf.layers.dense({ units: 3, activation: "softmax" }))

    // Compilando o modelo
    // optimizer: 'adam' - é o algoritmo de otimizacao usado para atualizar os pesos da rede
    // loss: 'categoricalCrossentropy' - é a funcao de perda usada para medir o quao errado o modelo esta
    // metrics: ['accuracy'] - é a metrica usada para avaliar a precisao do modelo

    // loss: 'categoricalCrossentropy' - é a funcao de perda usada para medir o quao errado o modelo esta
    // categoria premium: [1, 0, 0]

    // quanto mais distante da previsao do modelo da respota correta
    // maior o erro (loss)
    // Exemplo classico: classifcacao de imagens, recomendacao, categorizacao de texto, etc.
    //  qualquer coisa em que a resposta certa é apenas uma entre varias possibilidades.

    model.compile({
        optimizer: "adam",
        loss: "categoricalCrossentropy",
        metrics: ["accuracy"],
    })

    // Treinando o modelo
    // verbose: desabilita o log interno
    // epochs: quantidade de vezes que vai rodar no dataset
    // shuffle: embaralha o dataset a cada epoca
    await model.fit(inputsXs, outputsYs, {
        verbose: 0,
        epochs: 100, // numero de vezes que o modelo vai repetir
        shuffle: true,
        // callbacks: {
        //     onEpochEnd: (epoch, logs) =>
        //         console.log(
        //             //     `
        //             //     Epoch ${epoch} - Loss: ${logs.loss} - Accuracy: ${logs.accuracy}
        //             // `
        //         ),
        // },
    })

    return model
}

async function predict(model, pessoaTensorNormalizado) {
    // transformar o array js para o tensor (tfjs)

    const tfInputs = tf.tensor2d(pessoaTensorNormalizado)

    //Faz a predicao (output sera um vetor de 3 probabilidades)
    const pred = model.predict(tfInputs)
    const predArray = await pred.array()

    return predArray[0].map((prob, index) => ({ prob, index }))

}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e
// const pessoas = [
// { nome: "Erick", idade: 30, cor: "azul", localizacao: nome: "Ana", idade: 25, cor: "vermelho", localizacao:
// { nome: "Ana", idade: 25, cor: "azul", localizacao: nome: "Ana", idade: 25, cor: "vermelho", localizacao:
// { nome: "Erick", idade: 30, cor: "azul", localizacao: nome: "Ana", idade: 25, cor: "vermelho", localizacao:

// Usamos apenas os dados numéricos, como a rede neural só enter
// tensorPessoasNormalizado corresponde ao dataset de
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 1, 0],
    [1, 0, 0, 1, 0, 0, 1],
]

// labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labels = ["premium", "medium", "basic"]
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1], // basic - Carlos
]

// Criamos tensores de entrada (xs) e saida (ys)
const inputsXs = tf.tensor2d(tensorPessoasNormalizado)
const outputsYs = tf.tensor2d(tensorLabels)

inputsXs.print()
outputsYs.print()

// quanto mais dados, melhor o modelo
const model = await trainModel(inputsXs, outputsYs)

const pessoa = {
    nome: "Murilo",
    idade: 28,
    cor: "verde",
    localizacao: "Curitiba",
}
// Normalizando a idade da nova pessoa usando o mesmo padrao o treino
// Exemplo: idade_min = 25, idade_max = 40 entao (28 - 25) / (40 - 25) = 0.2

const pessoaTensorNormalizado = [
    [
        0.2, // idade normalizada
        0, // cor azul
        0, // cor vermelho
        1, // cor verde
        0, // localização São Paulo
        0, // localização Rio
        1, // Localização Curitiba
    ],
]


const predictions = await predict(model, pessoaTensorNormalizado)
const results = predictions
    .sort((a, b) => b.prob - a.prob)
    .map(p => `${labels[p.index]} (${(p.prob * 100).toFixed(2)}%)`)
    .join('\n')

console.log(results)
