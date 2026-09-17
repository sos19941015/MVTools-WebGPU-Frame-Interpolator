const path = require('path');

module.exports = {
  mode: 'development',
  entry: {
    'mvtools-synthetic': './tests/mvtools-synthetic.ts',
    'mvtools-super-test': './tests/mvtools-super-test.ts',
    'mvtools-golden-motion-test': './tests/mvtools-golden-motion-test.ts',
    'mvt-pipeline-benchmark': './tests/mvt-pipeline-benchmark.ts',
    'dis-synthetic': './tests/dis-synthetic.ts',
  },
  output: {
    filename: '[name].js',
    path: path.resolve(__dirname, 'tests/dist'),
  },
  module: {
    rules: [{ test: /\.ts$/, use: 'ts-loader', exclude: /node_modules/ }],
  },
  resolve: { extensions: ['.ts', '.js'] },
  devtool: 'inline-source-map',
};
